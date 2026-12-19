#include "graphics/shader/recompiler/ir/passes/MovRelPruning.h"

#include <algorithm>
#include <map>
#include <optional>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

bool IsRegisterIndex(const Inst* inst) {
	if (inst == nullptr) return false;
	const auto opcode = inst->GetOpcode();
	return (opcode == ValueOpcode::IEqual32 || opcode == ValueOpcode::ULessThan32) &&
	       inst->Flags<IntegerCompareFlags>().register_index;
}

// V_MOVRELD matches M0 by IEqual32(M0, index); V_MOVRELS bisects it by ULessThan32(first, M0).
size_t IndexOperand(const Inst& compare) {
	return compare.GetOpcode() == ValueOpcode::IEqual32 ? 0u : 1u;
}

// Bounds of the operations whose bound follows from their operands' bounds.
template <typename Bound>
std::optional<uint32_t> Combine(const Inst& inst, Bound&& bound) {
	switch (inst.GetOpcode()) {
		case ValueOpcode::LogicalAnd:
		case ValueOpcode::BitwiseAnd32: return std::min(bound(0), bound(1));
		case ValueOpcode::IMul32:
			return static_cast<uint32_t>(
			    std::min<uint64_t>(uint64_t {bound(0)} * bound(1), UINT32_MAX));
		case ValueOpcode::BitFieldUExtract: {
			const auto offset = inst.Arg(1).Resolve(), width = inst.Arg(2).Resolve();
			if (!offset.IsImmediate() || !width.IsImmediate() || offset.U32() >= 32u ||
			    width.U32() > 32u - offset.U32())
				return UINT32_MAX;
			const auto mask = width.U32() == 32u ? UINT32_MAX : (1u << width.U32()) - 1u;
			return std::min(bound(0) >> offset.U32(), mask);
		}
		default: return std::nullopt;
	}
}

// Upper bounds of the values reaching M0, as a fixpoint from zero: a location's bound only grows,
// and its growth re-evaluates the locations that read it.
class Pruning {
public:
	void Run(const BlockList& blocks) {
		std::vector<Inst*> compares;
		for (auto* block: blocks)
			for (auto& inst: *block)
				if (IsRegisterIndex(&inst)) compares.push_back(&inst);
		for (auto* compare: compares) {
			const auto* first = compare->Arg(IndexOperand(*compare)).Resolve().TryInstruction();
			if (first != nullptr && first->GetOpcode() == ValueOpcode::ReadFirstLane &&
			    Confined(*compare, first->Arg(1)))
				m_confined.insert(compare);
			Locate(compare, false);
		}
		// A walk reruns whenever a location it reads grows, so walks wait for the rest to settle.
		while (!m_pending.empty() || !m_walks.empty()) {
			auto& queue    = m_pending.empty() ? m_walks : m_pending;
			auto* location = queue.back();
			queue.pop_back();
			location->queued = false;
			m_reader         = location;
			const auto next  = Evaluate(*location);
			if (next <= location->maximum) continue;
			// Widen a growing loop-carried bound; only stable finite bounds can prune registers.
			const bool widen =
			    location->inst->GetOpcode() == ValueOpcode::Phi && location->maximum != 0;
			location->maximum = widen ? UINT32_MAX : next;
			for (auto* reader: location->readers) Queue(*reader);
		}
		for (auto* block: blocks)
			ShareGroupTests(*block);
		for (auto* compare: compares) {
			compare->SetFlags(IntegerCompareFlags {});
			if (m_locations.at({compare, false}).maximum == 0) compare->ReplaceUsesWith(Value(false));
		}
	}

private:
	void ShareGroupTests(Block& block) {
		constexpr size_t SHARED_TEST_INSTRUCTIONS = 2u;

		std::map<std::pair<const Inst*, uint32_t>, std::vector<Block::iterator>> levels;
		for (auto inst = block.begin(); inst != block.end(); ++inst) {
			if (inst->GetOpcode() != ValueOpcode::ULessThan32 || !IsRegisterIndex(&*inst) ||
			    m_locations.at({&*inst, false}).maximum == 0)
				continue;
			const auto  upper_half = inst->Arg(0).Resolve().U32() + 1u;
			const auto  bit        = upper_half & (0u - upper_half);
			const auto* m0         = inst->Arg(1).Resolve().TryInstruction();
			if (m0 != nullptr && bit < MOVRELS_GROUP_SIZE) levels[{m0, bit}].push_back(inst);
		}
		for (const auto& [level, compares]: levels) {
			if (compares.size() <= SHARED_TEST_INSTRUCTIONS) continue;
			const auto first  = compares.front();
			const auto masked = block.PrependNewInst(first, ValueOpcode::BitwiseAnd32,
			                                         {first->Arg(1), Value(level.second)});
			const auto shared =
			    block.PrependNewInst(first, ValueOpcode::INotEqual32, {Value(&*masked), Value(0u)});
			for (const auto& compare: compares)
				compare->ReplaceUsesWith(Value(&*shared));
		}
	}

	struct Location {
		const Inst* inst = nullptr;
		// The bound of a ReadFirstLane source over the lanes its EXEC enables.
		bool                          active  = false;
		uint32_t                      maximum = 0;
		bool                          queued  = false;
		std::unordered_set<Location*> readers;
	};

	Location& Locate(const Inst* inst, bool active) {
		const auto [found, inserted] =
		    m_locations.try_emplace({inst, active}, Location {.inst = inst, .active = active});
		if (inserted) Queue(found->second);
		return found->second;
	}

	void Queue(Location& location) {
		if (!std::exchange(location.queued, true))
			(location.active ? m_walks : m_pending).push_back(&location);
	}

	uint32_t Read(const Inst* inst, bool active) {
		auto& location = Locate(inst, active);
		location.readers.insert(m_reader);
		return location.maximum;
	}

	uint32_t Maximum(Value value) {
		value = value.Resolve();
		if (!value.IsImmediate()) return Read(value.TryInstruction(), false);
		return value.GetType() == Type::U1 ? value.U1() : value.U32();
	}

	uint32_t Evaluate(const Location& location) {
		const auto& inst = *location.inst;
		if (location.active) {
			m_memo.clear();
			return Active(inst.Arg(0), inst.Arg(1).Resolve().TryInstruction(), true);
		}
		const auto bound = [&](size_t arg) {
			if (arg == IndexOperand(inst) && m_confined.contains(&inst))
				return Read(inst.Arg(arg).Resolve().TryInstruction(), true);
			return Maximum(inst.Arg(arg));
		};
		switch (inst.GetOpcode()) {
			case ValueOpcode::Phi: {
				uint32_t result = 0;
				for (size_t arg = 0; arg < inst.NumArgs(); ++arg) result = std::max(result, bound(arg));
				return result;
			}
			case ValueOpcode::SelectU32: return bound(0) == 0 ? bound(2) : std::max(bound(1), bound(2));
			// ReadFirstLane takes lane zero for empty EXEC, so the source bound covers every lane.
			case ValueOpcode::ReadFirstLane: return bound(0);
			case ValueOpcode::IEqual32:
				for (size_t arg = 0; arg < 2; ++arg) {
					const auto value = inst.Arg(arg).Resolve();
					if (value.IsImmediate() && value.U32() > bound(arg ^ 1u)) return 0;
				}
				return 1;
			case ValueOpcode::ULessThan32: {
				const auto left = inst.Arg(0).Resolve();
				return !left.IsImmediate() || left.U32() < bound(1);
			}
			default: return Combine(inst, bound).value_or(inst.GetType() == Type::U1 ? 1u : UINT32_MAX);
		}
	}

	// The bound of `value` on the lanes `exec` enables (any lane when null), where a predicated
	// VGPR write whose predicate `exec` implies holds its new value. A back edge carries a value
	// from an earlier iteration, whose predicates `exec` does not describe.
	uint32_t Active(Value value, Inst* exec, bool whole) {
		value      = value.Resolve();
		auto* inst = value.TryInstruction();
		if (inst == nullptr) return Maximum(value);
		// A Phi arm that is the Phi itself adds no value; another cycle takes the global bound.
		const auto* innermost = m_phis.empty() ? nullptr : m_phis.back();
		if (whole && inst == innermost) return 0;
		if (std::ranges::find(m_phis, inst) != m_phis.end()) return Maximum(value);
		// Cutting the innermost Phi's own arm makes a result hold only under that Phi; an outer Phi
		// gives its global bound, which holds anywhere.
		const auto key = std::tuple {inst, exec, whole, innermost};
		if (const auto found = m_memo.find(key); found != m_memo.end()) return found->second;
		const auto arm    = [&](size_t index) { return Active(inst->Arg(index), exec, whole); };
		uint32_t   result = 0;
		switch (inst->GetOpcode()) {
			case ValueOpcode::SelectU32:
				if (exec != nullptr && Implies(Value(exec), inst->Arg(0))) {
					result = arm(1);
				} else if (Maximum(inst->Arg(0)) == 0) {
					result = arm(2);
				} else {
					result = std::max(arm(1), arm(2));
				}
				break;
			case ValueOpcode::Phi:
				m_phis.push_back(inst);
				for (size_t index = 0; index < inst->NumArgs(); ++index) {
					const bool carried = Dominates(inst->Parent(), inst->PhiBlock(index));
					result = std::max(result, Active(inst->Arg(index), carried ? nullptr : exec, true));
				}
				m_phis.pop_back();
				break;
			default: {
				const auto combined = Combine(
				    *inst, [&](size_t index) { return Active(inst->Arg(index), exec, false); });
				result = combined ? *combined : Maximum(value);
			}
		}
		return m_memo[key] = result;
	}

	// Whether every lane `predicate` enables has `condition`. A loop Phi does when every arm does
	// and `condition` is defined before the loop: back edges then only combine the Phis being
	// proven with further masks.
	bool Implies(Value predicate, Value condition) {
		predicate = predicate.Resolve();
		condition = condition.Resolve();
		if (predicate == condition) return true;
		const auto* inst = predicate.TryInstruction();
		if (inst == nullptr) return false;
		if (inst->GetOpcode() == ValueOpcode::LogicalAnd)
			return Implies(inst->Arg(0), condition) || Implies(inst->Arg(1), condition);
		if (inst->GetOpcode() != ValueOpcode::Phi) return false;
		if (std::ranges::find(m_assumed, inst) != m_assumed.end()) return true;
		const auto* defined = condition.TryInstruction();
		if (defined == nullptr || defined->Parent() == inst->Parent() ||
		    !Dominates(defined->Parent(), inst->Parent()))
			return false;
		m_assumed.push_back(inst);
		bool all = true;
		for (size_t index = 0; all && index < inst->NumArgs(); ++index)
			all = Implies(inst->Arg(index), condition);
		m_assumed.pop_back();
		return all;
	}

	// Whether a register-index comparison only decides lanes whose EXEC implies `exec`: V_MOVRELD
	// masks its match with EXEC, and V_MOVRELS bisects into a value it writes under EXEC.
	bool Confined(const Inst& value, Value exec) {
		return std::ranges::all_of(value.Uses(), [&](const Use& use) {
			const auto& user = *use.user;
			switch (user.GetOpcode()) {
				case ValueOpcode::LogicalAnd: return Implies(user.Arg(use.operand ^ 1u), exec);
				case ValueOpcode::SelectU32:
					if (use.operand == 0u || IsRegisterIndex(user.Arg(0).Resolve().TryInstruction()))
						return Confined(user, exec);
					return use.operand == 1u && Implies(user.Arg(0), exec);
				default: return false;
			}
		});
	}

	bool Dominates(const Block* dominator, const Block* block) {
		const auto [found, inserted] = m_dominance.try_emplace({dominator, block}, true);
		if (!inserted) return found->second;
		std::vector<const Block*>        pending {block};
		std::unordered_set<const Block*> visited {block};
		while (!pending.empty()) {
			const auto* current = pending.back();
			pending.pop_back();
			if (current == dominator) continue;
			if (current->ImmPredecessors().empty()) return found->second = false;
			for (const auto* previous: current->ImmPredecessors())
				if (visited.insert(previous).second) pending.push_back(previous);
		}
		return true;
	}

	std::unordered_set<const Inst*>                                             m_confined;
	std::map<std::pair<const Inst*, bool>, Location>                            m_locations;
	std::vector<Location*>                                                      m_pending;
	std::vector<Location*>                                                      m_walks;
	Location*                                                                   m_reader = nullptr;
	std::vector<const Inst*>                                                    m_phis;
	std::map<std::tuple<const Inst*, const Inst*, bool, const Inst*>, uint32_t> m_memo;
	std::vector<const Inst*>                                                    m_assumed;
	std::map<std::pair<const Block*, const Block*>, bool>                       m_dominance;
};

} // namespace

void PruneMovRelCandidates(const BlockList& blocks) {
	Pruning().Run(blocks);
}

} // namespace Libs::Graphics::ShaderRecompiler::IR

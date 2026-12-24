#include "graphics/shader/recompiler/ir/passes/InactiveLanes.h"

#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

// A condition of a lane that holds: twice the index of its instruction, plus one for its negation.
using Fact = uint32_t;

// What holds on every lane that reads a value, sorted. Unknown is every condition: no reader so
// far, or a condition that is never true.
struct Facts {
	bool              all = true;
	std::vector<Fact> set;

	bool               operator==(const Facts&) const = default;
	[[nodiscard]] bool Has(Fact fact) const { return all || std::ranges::binary_search(set, fact); }
	void               Add(const Facts& other) {
		if (all || other.set.empty()) {
			all |= other.all;
			if (all) set.clear();
			return;
		}
		std::vector<Fact> both;
		std::ranges::set_union(set, other.set, std::back_inserter(both));
		set = std::move(both);
	}
	void Add(Fact fact) {
		if (all) return;
		const auto at = std::ranges::lower_bound(set, fact);
		if (at == set.end() || *at != fact) set.insert(at, fact);
	}
	void Keep(const Facts& other) {
		if (other.all) return;
		if (std::exchange(all, false)) {
			set = other.set;
			return;
		}
		std::erase_if(set, [&](Fact fact) { return !std::ranges::binary_search(other.set, fact); });
	}
};

const Facts None {.all = false, .set = {}};
const Facts All {};

// Operations whose result on a lane depends on that lane's operands alone.
bool IsLaneLocal(ValueOpcode opcode) {
	return (opcode >= ValueOpcode::BitCastU16F16 && opcode <= ValueOpcode::BitFieldSExtract) ||
	       (opcode >= ValueOpcode::SelectU1 && opcode <= ValueOpcode::FPFract64) ||
	       opcode == ValueOpcode::SelectU32 || opcode == ValueOpcode::MakeImageAddress ||
	       opcode == ValueOpcode::Identity;
}

bool IsSelect(ValueOpcode opcode) {
	return opcode == ValueOpcode::SelectU32 || opcode == ValueOpcode::SelectF32 ||
	       opcode == ValueOpcode::SelectF64 || opcode == ValueOpcode::SelectU1;
}

// Memory operations that look at their operands only on the lanes of their last one.
bool IsGuarded(ValueOpcode opcode) {
	if (opcode == ValueOpcode::ReadConstBuffer) return false;
	const auto shared = SharedAccessOf(opcode);
	const auto image  = ImageOpcodeInfoOf(opcode).access;
	return BufferAccessOf(opcode) != BufferAccess::None ||
	       AddressOpcodeInfoOf(opcode).access != AddressAccess::None ||
	       shared == SharedAccess::Read || shared == SharedAccess::Write ||
	       shared == SharedAccess::Atomic || image == ImageAccess::Write ||
	       image == ImageAccess::Atomic || opcode == ValueOpcode::ImageRead;
}

class InactiveLanes {
public:
	explicit InactiveLanes(Program& program): m_program(program) {}

	uint32_t Run() {
		if (!OrderBlocks()) return 0;
		for (auto* block: m_program.blocks) {
			for (auto& inst: *block) {
				m_index.emplace(&inst, static_cast<uint32_t>(m_insts.size()));
				m_insts.push_back(&inst);
			}
		}
		FindFacts();
		FindReaders();

		// The decisions all speak of the program as it was, so they are made before the first
		// change.
		std::vector<Change> changes;
		m_changes = &changes;
		for (uint32_t index = 0; index < m_insts.size(); ++index) {
			if (!m_readers[index].all) Visit(index);
		}
		for (const auto& change: changes)
			change.inst->SetArg(change.operand, change.value);
		return static_cast<uint32_t>(changes.size());
	}

private:
	static constexpr uint32_t NoBlock = UINT32_MAX;

	struct Change {
		Inst*  inst;
		size_t operand;
		Value  value;
	};

	// Reverse postorder and immediate dominators. Fails with blocks the entry does not reach.
	bool OrderBlocks() {
		const auto& blocks = m_program.blocks;
		if (blocks.empty()) return false;
		std::unordered_map<const Block*, uint32_t> place;
		std::vector<std::pair<Block*, size_t>>     stack {{blocks.front(), 0}};
		std::vector<Block*>                        order;
		place.emplace(blocks.front(), NoBlock);
		while (!stack.empty()) {
			auto& [block, next]   = stack.back();
			const auto successors = block->ImmSuccessors();
			if (next == successors.size()) {
				order.push_back(block);
				stack.pop_back();
				continue;
			}
			auto* successor = successors[next++];
			if (place.emplace(successor, NoBlock).second) stack.emplace_back(successor, 0);
		}
		if (order.size() != blocks.size()) return false;
		std::ranges::reverse(order);
		for (uint32_t index = 0; index < order.size(); ++index)
			place[order[index]] = index;
		m_order = order;
		m_dominator.assign(order.size(), NoBlock);
		m_dominator[0] = 0;
		for (bool changed = true; changed;) {
			changed = false;
			for (uint32_t index = 1; index < order.size(); ++index) {
				uint32_t dominator = NoBlock;
				for (const auto* predecessor: order[index]->ImmPredecessors()) {
					auto at = place.at(predecessor);
					if (m_dominator[at] == NoBlock) continue;
					if (dominator == NoBlock) {
						dominator = at;
						continue;
					}
					while (at != dominator) {
						while (at > dominator)
							at = m_dominator[at];
						while (dominator > at)
							dominator = m_dominator[dominator];
					}
				}
				if (dominator != m_dominator[index]) {
					m_dominator[index] = dominator;
					changed            = true;
				}
			}
		}
		m_place = std::move(place);
		return true;
	}

	[[nodiscard]] bool Dominates(uint32_t dominator, uint32_t block) const {
		while (block > dominator)
			block = m_dominator[block];
		return block == dominator;
	}

	// What passes from a block to a Phi of its successor, or back. A condition the Phi's block
	// comes before is another one the next time around a loop.
	[[nodiscard]] Facts AcrossEdge(Facts facts, const Inst& phi) const {
		const auto to = m_place.at(phi.Parent());
		std::erase_if(facts.set, [&](Fact fact) {
			return Dominates(to, m_place.at(m_insts[fact / 2u]->Parent()));
		});
		return facts;
	}

	[[nodiscard]] const Facts& FactsOf(Value value, bool holds) const {
		value = value.Resolve();
		if (value.IsImmediate()) return value.U1() == holds ? None : All;
		return (holds ? m_true : m_false)[m_index.at(value.TryInstruction())];
	}

	// What else holds on a lane where a condition does, or does not.
	[[nodiscard]] Facts Implied(uint32_t index, bool holds) const {
		const auto& inst = *m_insts[index];
		const auto  both = [&](Value a, bool a_holds, Value b, bool b_holds) {
			auto facts = FactsOf(a, a_holds);
			facts.Add(FactsOf(b, b_holds));
			return Contradicts(facts) ? All : facts;
		};
		const auto either = [&](Facts a, const Facts& b) {
			a.Keep(b);
			return a;
		};
		Facts facts = None;
		switch (inst.GetOpcode()) {
			case ValueOpcode::Identity:
			case ValueOpcode::LogicalNot:
				facts = FactsOf(inst.Arg(0), holds == (inst.GetOpcode() == ValueOpcode::Identity));
				break;
			case ValueOpcode::LogicalAnd:
			case ValueOpcode::LogicalOr:
				facts = holds == (inst.GetOpcode() == ValueOpcode::LogicalAnd)
				            ? both(inst.Arg(0), holds, inst.Arg(1), holds)
				            : either(FactsOf(inst.Arg(0), holds), FactsOf(inst.Arg(1), holds));
				break;
			case ValueOpcode::LogicalXor:
				facts = either(both(inst.Arg(0), true, inst.Arg(1), !holds),
				               both(inst.Arg(0), false, inst.Arg(1), holds));
				break;
			case ValueOpcode::SelectU1:
				facts = either(both(inst.Arg(0), true, inst.Arg(1), holds),
				               both(inst.Arg(0), false, inst.Arg(2), holds));
				break;
			case ValueOpcode::Phi:
				facts = All;
				for (size_t arg = 0; arg < inst.NumArgs(); ++arg)
					facts.Keep(FactsOf(inst.Arg(arg), holds));
				facts = AcrossEdge(std::move(facts), inst);
				break;
			default: break;
		}
		facts.Add(index * 2u + (holds ? 0u : 1u));
		return facts;
	}

	// A condition and its negation: no lane is here.
	static bool Contradicts(const Facts& facts) {
		for (size_t at = 1; at < facts.set.size(); ++at)
			if ((facts.set[at] ^ facts.set[at - 1]) == 1u) return true;
		return false;
	}

	// From everything downward: a loop's condition keeps what each way into it does.
	void FindFacts() {
		m_true.assign(m_insts.size(), All);
		m_false.assign(m_insts.size(), All);
		for (bool changed = true; changed;) {
			changed = false;
			for (const auto* block: m_order) {
				for (const auto& inst: *block) {
					if (inst.GetOpcode() == ValueOpcode::Phi ? !IsCondition(inst)
					                                         : inst.GetType() != Type::U1) {
						continue;
					}
					const auto index = m_index.at(&inst);
					for (const bool holds: {false, true}) {
						auto& known = (holds ? m_true : m_false)[index];
						auto  facts = Implied(index, holds);
						// Only ever fewer, whatever the order of the visits.
						if (!known.all) facts.Keep(known);
						if (facts == known) continue;
						known   = std::move(facts);
						changed = true;
					}
				}
			}
		}
	}

	static bool IsCondition(const Inst& phi) { return phi.GetType() == Type::U1; }

	// Whether a condition holds, or does not, on every lane with these facts.
	[[nodiscard]] bool Holds(const Facts& facts, Value condition, bool holds,
	                         uint32_t depth = 0) const {
		condition = condition.Resolve();
		if (condition.IsImmediate()) return condition.U1() == holds;
		const auto* inst = condition.TryInstruction();
		if (facts.Has(m_index.at(inst) * 2u + (holds ? 0u : 1u))) return true;
		if (depth == 4u) return false;
		const auto opcode = inst->GetOpcode();
		if (opcode == ValueOpcode::LogicalNot)
			return Holds(facts, inst->Arg(0), !holds, depth + 1u);
		if (opcode != ValueOpcode::LogicalAnd && opcode != ValueOpcode::LogicalOr) return false;
		const bool first = Holds(facts, inst->Arg(0), holds, depth + 1u);
		if (first != (holds == (opcode == ValueOpcode::LogicalAnd))) return first;
		return Holds(facts, inst->Arg(1), holds, depth + 1u);
	}

	// What an operand is on the lanes with these facts, past the selects that they settle.
	[[nodiscard]] Value Settle(Value value, const Facts& facts) const {
		while (true) {
			value            = value.Resolve();
			const auto* inst = value.TryInstruction();
			if (inst == nullptr || facts.all || !IsSelect(inst->GetOpcode()) ||
			    !m_index.contains(inst))
				return value;
			if (Holds(facts, inst->Arg(0), true)) {
				value = inst->Arg(1);
			} else if (Holds(facts, inst->Arg(0), false)) {
				value = inst->Arg(2);
			} else {
				return value;
			}
		}
	}

	void Reads(Inst& reader, size_t operand, const Facts& facts) {
		const auto value = Settle(reader.Arg(operand), facts);
		if (m_changes != nullptr) {
			if (value != reader.Arg(operand).Resolve())
				m_changes->push_back({&reader, operand, value});
			return;
		}
		auto* inst = value.TryInstruction();
		if (inst == nullptr) return;
		const auto found = m_index.find(inst);
		if (found == m_index.end()) return;
		auto& known = m_readers[found->second];
		if (!known.all && known.set.empty()) return;
		const auto before = known.all ? SIZE_MAX : known.set.size();
		known.Keep(facts);
		if (known.all || known.set.size() == before) return;
		if (!std::exchange(m_queued[found->second], uint8_t {1}))
			m_pending.push_back(found->second);
	}

	// The lanes that read the operands of an instruction, from those that read its result.
	void Visit(uint32_t index) {
		auto&      inst   = *m_insts[index];
		const auto opcode = inst.GetOpcode();
		const auto facts  = m_readers[index];
		const auto with   = [&](Value condition, bool holds) {
			auto more = facts;
			more.Add(FactsOf(condition, holds));
			return Contradicts(more) ? All : more;
		};
		if (opcode == ValueOpcode::Phi) {
			const auto across = AcrossEdge(facts, inst);
			for (size_t arg = 0; arg < inst.NumArgs(); ++arg)
				Reads(inst, arg, across);
		} else if (IsSelect(opcode)) {
			Reads(inst, 0, facts);
			Reads(inst, 1, with(inst.Arg(0), true));
			auto       other     = with(inst.Arg(0), false);
			const auto condition = inst.Arg(0).Resolve();
			// Neither half of a condition says why it does not hold, unless the other half does.
			if (const auto* both = condition.TryInstruction();
			    !other.all && both != nullptr && both->GetOpcode() == ValueOpcode::LogicalAnd) {
				for (uint32_t arg = 0; arg < 2u; ++arg) {
					if (Holds(facts, both->Arg(arg), true))
						other.Add(FactsOf(both->Arg(arg ^ 1u), false));
				}
				if (Contradicts(other)) other = All;
			}
			Reads(inst, 2, other);
		} else if (IsLaneLocal(opcode)) {
			for (size_t arg = 0; arg < inst.NumArgs(); ++arg)
				Reads(inst, arg, facts);
		} else if (IsGuarded(opcode)) {
			const auto last   = inst.NumArgs() - 1u;
			const auto active = with(inst.Arg(last), true);
			Reads(inst, 0, SharedAccessOf(opcode) == SharedAccess::None ? None : active);
			for (size_t arg = 1; arg < last; ++arg)
				Reads(inst, arg, active);
			Reads(inst, last, None);
		} else if (opcode == ValueOpcode::ImageSampleRaw && !SamplesQuad(inst)) {
			// Runs on every lane, but for a coordinate nothing depends on.
			Reads(inst, 0, None);
			Reads(inst, 1, None);
			Reads(inst, 2, facts);
			Reads(inst, 3, None);
		} else {
			for (size_t arg = 0; arg < inst.NumArgs(); ++arg)
				Reads(inst, arg, None);
		}
	}

	// Whether it takes its level from the coordinates of the lanes beside.
	[[nodiscard]] bool SamplesQuad(const Inst& inst) const {
		const auto flags =
		    m_program.memory_info[inst.Flags<MemoryFlags>().index].image_sample_flags;
		return m_program.stage == ShaderType::Pixel &&
		       (flags & (Decoder::ImageSampleFlagDerivative | Decoder::ImageSampleFlagLod |
		                 Decoder::ImageSampleFlagLevelZero)) == 0u;
	}

	void FindReaders() {
		m_readers.assign(m_insts.size(), All);
		m_queued.assign(m_insts.size(), 0u);
		const auto root = [&](uint32_t index) {
			m_readers[index] = None;
			if (!std::exchange(m_queued[index], uint8_t {1})) m_pending.push_back(index);
		};
		for (uint32_t index = 0; index < m_insts.size(); ++index) {
			const auto& inst = *m_insts[index];
			// Without a user of its own block list, what reads it is not known.
			if (inst.MayHaveSideEffects() || std::ranges::any_of(inst.Uses(), [&](const Use& use) {
				    return !m_index.contains(use.user);
			    })) {
				root(index);
			}
		}
		for (const auto& write: m_program.scalar_writes) {
			if (const auto* inst = write.value.TryInstruction();
			    inst != nullptr && m_index.contains(inst)) {
				root(m_index.at(inst));
			}
		}
		while (!m_pending.empty()) {
			const auto index = m_pending.back();
			m_pending.pop_back();
			m_queued[index] = 0u;
			Visit(index);
		}
	}

	Program&                                   m_program;
	std::vector<Block*>                        m_order;
	std::unordered_map<const Block*, uint32_t> m_place;
	std::vector<uint32_t>                      m_dominator;
	std::vector<Inst*>                         m_insts;
	std::unordered_map<const Inst*, uint32_t>  m_index;
	std::vector<Facts>                         m_true;  // What else holds where a condition does.
	std::vector<Facts>                         m_false; // ... where it does not.
	std::vector<Facts>    m_readers; // What holds on the lanes that read a value.
	std::vector<uint8_t>  m_queued;
	std::vector<uint32_t> m_pending;
	std::vector<Change>*  m_changes = nullptr;
};

} // namespace

uint32_t DropInactiveLaneValues(Program& program) {
	return InactiveLanes(program).Run();
}

} // namespace Libs::Graphics::ShaderRecompiler::IR

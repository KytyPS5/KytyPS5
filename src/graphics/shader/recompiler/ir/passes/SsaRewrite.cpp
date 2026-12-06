#include "graphics/shader/recompiler/ir/passes/SsaRewrite.h"

#include <algorithm>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

// A variable's tag; the ones below Goto index Block::ssa_values, goto variable i is Goto + i.
enum Tag : uint32_t {
	Sgpr      = 0,
	ThreadBit = Sgpr + NumScalarRegs,
	MaskTag   = ThreadBit + NumScalarRegs,
	Vgpr      = MaskTag + NumScalarRegs,
	Scc       = Vgpr + NumVectorRegs,
	Exec,
	ExecLo,
	ExecHi,
	Vcc,
	VccLo,
	VccHi,
	M0,
	Goto,
};
static_assert(std::tuple_size_v<decltype(Block::ssa_values)> == Goto);

uint32_t RegisterTag(uint32_t base, uint32_t index, uint32_t count) {
	if (index >= count) {
		EXIT("SSA register index is out of range: %u", index);
	}
	return base + index;
}

// SCC, EXEC, VCC, the thread-bit and mask-tag views and goto variables are U1.
Type TypeOf(uint32_t tag) {
	const bool u1 =
	    (tag >= ThreadBit && tag < Vgpr) || tag == Scc || tag == Exec || tag == Vcc || tag >= Goto;
	return u1 ? Type::U1 : Type::U32;
}

Value Zero(Type type) {
	return type == Type::U1 ? Value(false) : Value(0u);
}

class Pass {
public:
	explicit Pass(const BlockList& order) {
		for (uint32_t index = 0; index < order.size(); index++) {
			order_index[order[index]] = index;
		}
	}

	void SetVisitedThrough(uint32_t index) { visited_through = index; }

	void Write(uint32_t tag, Block* block, Value value) { Def(block, tag) = value; }

	Value Read(uint32_t tag, Block* block) {
		const size_t chain_base = chain.size();
		Value        result;
		while (true) {
			if (const auto& def = Def(block, tag); !def.IsEmpty()) {
				result = def;
				break;
			}
			const auto predecessors = block->ImmPredecessors();
			if (predecessors.size() == 1) {
				// The common single-predecessor case needs no phi.
				chain.push_back(std::exchange(block, predecessors.front()));
				continue;
			}
			if (predecessors.empty()) {
				result = Zero(TypeOf(tag));
			} else if (join_depth < MaxJoinDepth && PredecessorsVisitedFirst(block, predecessors)) {
				result = ReadJoin(tag, block, predecessors);
			} else {
				// A join block's phi is the variable's definition there, which breaks cycles.
				const auto phi = block->PrependNewInst(block->begin(), ValueOpcode::Phi);
				phi->SetFlags(TypeOf(tag));
				result = Value(&*phi);
				pending_phis.push_back({phi, tag, false});
			}
			Write(tag, block, result);
			break;
		}
		for (size_t link = chain_base; link < chain.size(); link++) {
			Write(tag, chain[link], result);
		}
		chain.resize(chain_base);
		return result;
	}

	void EvaluatePendingPhis() {
		for (size_t index = 0; index < pending_phis.size(); index++) {
			const auto [phi, tag, filled] = pending_phis[index];
			if (filled) {
				continue;
			}
			for (auto* predecessor: phi->Parent()->ImmPredecessors()) {
				phi->AddPhiOperand(predecessor, Read(tag, predecessor));
			}
		}
	}

	void ResolveTrivialPhis() {
		std::vector<Inst*> worklist;
		worklist.reserve(pending_phis.size());
		for (const auto& pending: pending_phis) {
			worklist.push_back(&*pending.phi);
		}
		while (!worklist.empty()) {
			auto* phi = worklist.back();
			worklist.pop_back();
			if (phi->GetOpcode() == ValueOpcode::Void) {
				continue;
			}
			Value same;
			bool  trivial = true;
			for (size_t index = 0; index < phi->NumArgs(); index++) {
				const auto operand = phi->Arg(index).Resolve();
				if (operand == same || operand == Value(phi)) {
					continue;
				}
				if (!same.IsEmpty()) {
					trivial = false;
					break;
				}
				same = operand;
			}
			if (!trivial) {
				continue;
			}
			if (same.IsEmpty()) {
				same = Zero(phi->Flags<Type>());
			}
			// Phi users may have become trivial.
			for (const auto& use: phi->Uses()) {
				if (use.user->GetOpcode() == ValueOpcode::Phi && use.user != phi) {
					worklist.push_back(use.user);
				}
			}
			phi->ReplaceUsesWith(same, false);
		}
		for (const auto& pending: pending_phis) {
			if (pending.phi->GetOpcode() == ValueOpcode::Void) {
				pending.phi->Parent()->Instructions().erase(pending.phi);
			}
		}
	}

private:
	struct PendingPhi {
		Block::iterator phi;
		uint32_t        tag;
		bool            filled;
	};

	static constexpr uint32_t MaxJoinDepth = 64;

	bool PredecessorsVisitedFirst(const Block* block, std::span<Block* const> predecessors) const {
		const auto own = order_index.find(block);
		if (own == order_index.end() || own->second > visited_through) {
			return false;
		}
		return std::ranges::all_of(predecessors, [&](const Block* predecessor) {
			const auto found = order_index.find(predecessor);
			return found != order_index.end() && found->second < own->second;
		});
	}

	Value ReadJoin(uint32_t tag, Block* block, std::span<Block* const> predecessors) {
		const size_t base = join_values.size();
		join_depth++;
		for (auto* predecessor: predecessors) {
			const auto value = Read(tag, predecessor);
			join_values.push_back(value);
		}
		join_depth--;
		Value same;
		bool  trivial = true;
		for (size_t index = base; index < join_values.size(); index++) {
			const auto value = join_values[index].Resolve();
			if (value == same) {
				continue;
			}
			if (!same.IsEmpty()) {
				trivial = false;
				break;
			}
			same = value;
		}
		Value result = same;
		if (!trivial) {
			const auto phi = block->PrependNewInst(block->begin(), ValueOpcode::Phi);
			phi->SetFlags(TypeOf(tag));
			for (size_t index = 0; index < predecessors.size(); index++) {
				phi->AddPhiOperand(predecessors[index], join_values[base + index]);
			}
			pending_phis.push_back({phi, tag, true});
			result = Value(&*phi);
		}
		join_values.resize(base);
		return result;
	}

	Value& Def(Block* block, uint32_t tag) {
		return tag < Goto ? block->ssa_values[tag] : goto_variables[tag][block];
	}

	std::unordered_map<uint32_t, std::unordered_map<Block*, Value>> goto_variables;
	std::vector<PendingPhi>                                         pending_phis;
	std::vector<Block*>                                             chain;
	std::vector<Value>                                              join_values;
	std::unordered_map<const Block*, uint32_t>                      order_index;
	uint32_t                                                        join_depth      = 0;
	uint32_t                                                        visited_through = 0;
};

// Returns whether the instruction was a register read, which is replaced and removed.
bool VisitInstruction(Pass& pass, Block* block, Inst& inst) {
	const auto scalar = [&](uint32_t base) {
		return RegisterTag(base, RegIndex(inst.Arg(0).ScalarRegister()), NumScalarRegs);
	};
	const auto vector = [&] {
		return RegisterTag(Vgpr, RegIndex(inst.Arg(0).VectorRegister()), NumVectorRegs);
	};
	const auto write = [&](uint32_t tag, Value value) {
		pass.Write(tag, block, value);
		return false;
	};
	const auto read = [&](uint32_t tag) {
		inst.ReplaceUsesWith(pass.Read(tag, block), false);
		return true;
	};
	switch (inst.GetOpcode()) {
		case ValueOpcode::SetScalarRegister: return write(scalar(Sgpr), inst.Arg(1));
		case ValueOpcode::SetThreadBitScalarRegister: return write(scalar(ThreadBit), inst.Arg(1));
		case ValueOpcode::SetScalarMaskTag: return write(scalar(MaskTag), inst.Arg(1));
		case ValueOpcode::SetVectorRegister: return write(vector(), inst.Arg(1));
		case ValueOpcode::SetGotoVariable: return write(Goto + inst.Arg(0).U32(), inst.Arg(1));
		case ValueOpcode::SetScc: return write(Scc, inst.Arg(0));
		case ValueOpcode::SetExec: return write(Exec, inst.Arg(0));
		case ValueOpcode::SetExecLo: return write(ExecLo, inst.Arg(0));
		case ValueOpcode::SetExecHi: return write(ExecHi, inst.Arg(0));
		case ValueOpcode::SetVcc: return write(Vcc, inst.Arg(0));
		case ValueOpcode::SetVccLo: return write(VccLo, inst.Arg(0));
		case ValueOpcode::SetVccHi: return write(VccHi, inst.Arg(0));
		case ValueOpcode::SetM0: return write(M0, inst.Arg(0));
		case ValueOpcode::GetScalarRegister: return read(scalar(Sgpr));
		case ValueOpcode::GetThreadBitScalarRegister: return read(scalar(ThreadBit));
		case ValueOpcode::GetScalarMaskTag: return read(scalar(MaskTag));
		case ValueOpcode::GetVectorRegister: return read(vector());
		case ValueOpcode::GetGotoVariable: return read(Goto + inst.Arg(0).U32());
		case ValueOpcode::GetScc: return read(Scc);
		case ValueOpcode::GetExec: return read(Exec);
		case ValueOpcode::GetExecLo: return read(ExecLo);
		case ValueOpcode::GetExecHi: return read(ExecHi);
		case ValueOpcode::GetVcc: return read(Vcc);
		case ValueOpcode::GetVccLo: return read(VccLo);
		case ValueOpcode::GetVccHi: return read(VccHi);
		case ValueOpcode::GetM0: return read(M0);
		default: return false;
	}
}

// A read must reach the definitions of its dominators, so blocks are visited in reverse
// post-order from the entry.
BlockList ReversePostOrder(const BlockList& blocks) {
	BlockList                              order;
	std::unordered_set<Block*>             visited {blocks.front()};
	std::vector<std::pair<Block*, size_t>> stack {{blocks.front(), 0}};
	while (!stack.empty()) {
		auto& [block, next] = stack.back();
		if (const auto successors = block->ImmSuccessors(); next < successors.size()) {
			if (auto* successor = successors[next++]; visited.insert(successor).second) {
				stack.push_back({successor, 0});
			}
			continue;
		}
		order.push_back(block);
		stack.pop_back();
	}
	std::ranges::reverse(order);
	// Unreachable blocks still hold register reads.
	for (auto* block: blocks) {
		if (!visited.contains(block)) {
			order.push_back(block);
		}
	}
	return order;
}

} // namespace

void RewriteToSsa(const BlockList& blocks) {
	const auto order = ReversePostOrder(blocks);
	Pass       pass(order);
	for (uint32_t index = 0; index < order.size(); index++) {
		auto* block = order[index];
		pass.SetVisitedThrough(index);
		for (auto inst = block->begin(); inst != block->end();) {
			inst = VisitInstruction(pass, block, *inst) ? block->Instructions().erase(inst)
			                                            : std::next(inst);
		}
	}
	pass.SetVisitedThrough(UINT32_MAX);
	pass.EvaluatePendingPhis();
	pass.ResolveTrivialPhis();
}

} // namespace Libs::Graphics::ShaderRecompiler::IR

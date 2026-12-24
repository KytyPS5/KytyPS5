#include "graphics/shader/recompiler/ir/passes/SsaRewrite.h"

#include <algorithm>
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
	// Call scalars (ValueOpcode::GetCallScalar) follow the goto variables.
	CallScalar = Goto + (1u << 30u),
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
	const bool u1 = (tag >= ThreadBit && tag < Vgpr) || tag == Scc || tag == Exec || tag == Vcc ||
	                (tag >= Goto && tag < CallScalar);
	return u1 ? Type::U1 : Type::U32;
}

Value Zero(Type type) {
	return type == Type::U1 ? Value(false) : Value(0u);
}

class Pass {
public:
	void Write(uint32_t tag, Block* block, Value value) { Def(block, tag) = value; }

	Value Read(uint32_t tag, Block* block) {
		chain.clear();
		Value result;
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
			} else {
				// A join block's phi is the variable's definition there, which breaks cycles.
				const auto phi = block->PrependNewInst(block->begin(), ValueOpcode::Phi);
				phi->SetFlags(TypeOf(tag));
				result = Value(&*phi);
				pending_phis.push_back({phi, tag});
			}
			Write(tag, block, result);
			break;
		}
		for (auto* link: chain) {
			Write(tag, link, result);
		}
		return result;
	}

	void EvaluatePendingPhis() {
		for (size_t index = 0; index < pending_phis.size(); index++) {
			const auto [phi, tag] = pending_phis[index];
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
	};

	Value& Def(Block* block, uint32_t tag) {
		return tag < Goto ? block->ssa_values[tag] : goto_variables[tag][block];
	}

	std::unordered_map<uint32_t, std::unordered_map<Block*, Value>> goto_variables;
	std::vector<PendingPhi>                                         pending_phis;
	std::vector<Block*>                                             chain;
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
		case ValueOpcode::SetCallScalar: return write(CallScalar + inst.Arg(0).U32(), inst.Arg(1));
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
		case ValueOpcode::GetCallScalar: return read(CallScalar + inst.Arg(0).U32());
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
	Pass pass;
	for (auto* block: ReversePostOrder(blocks)) {
		for (auto inst = block->begin(); inst != block->end();) {
			inst = VisitInstruction(pass, block, *inst) ? block->Instructions().erase(inst)
			                                            : std::next(inst);
		}
	}
	pass.EvaluatePendingPhis();
	pass.ResolveTrivialPhis();
}

} // namespace Libs::Graphics::ShaderRecompiler::IR

#include "graphics/shader/recompiler/Tessellation.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/frontend/decode/ImageOps.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ConstantPropagation.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler {
namespace {

struct TessellationAddress {
	enum class Kind { Unknown, Affine, PackedControlPoint };
	Kind     kind        = Kind::Unknown;
	uint32_t coefficient = 0;
	uint32_t constant    = 0;

	bool operator==(const TessellationAddress&) const = default;
};

// Reflects the LS output stride, or the HS output stride and patch constant range.
void ReflectTessellationLayout(const Decoder::Program& program, bool local,
                               ShaderTessellationInputInfo& info) {
	// Registers tracks the VGPRs, then the SGPR codes through VCC_HI.
	constexpr uint32_t scalars = IR::NumScalarRegs + 2u;
	using namespace Decoder;
	using Address   = TessellationAddress;
	using Kind      = Address::Kind;
	using Registers = std::array<Address, IR::NumVectorRegs + scalars>;

	const auto control_points = local ? info.input_control_points : info.output_control_points;
	Registers  entry {}, registers;
	entry[local ? 3u : 1u] =
	    local ? Address {Kind::Affine, 1u, 0u} : Address {Kind::PackedControlPoint};
	const auto constant = [](uint32_t value) { return Address {Kind::Affine, 0u, value}; };
	// The packed HS ID holds the patch ordinal in bits 7:0 and the control point ID in bits
	// 12:8. Addresses vary with the control point ID at patch 0, as the frontend initializes v1,
	// or with the patch ordinal when one output control point makes each HS lane one patch.
	const bool single = !local && control_points == 1u;
	const auto patch  = single ? Address {Kind::Affine, 1u, 0u} : constant(0u);
	const auto point  = single ? constant(0u) : Address {Kind::Affine, 1u, 0u};
	const auto read   = [&](const Operand& operand) -> Address {
		if (operand.absolute || operand.negate || operand.sdwa_sext || operand.op_sel ||
		    operand.op_sel_hi || operand.negate_hi || operand.dpp)
			return {};
		Address value;
		if (operand.kind == OperandKind::IntegerInlineConstant ||
		    operand.kind == OperandKind::LiteralConstant) {
			value = constant(operand.value);
		} else if (operand.kind == OperandKind::Vgpr) {
			value = registers.at(operand.reg);
		} else if (uint32_t code = 0; CFG::ScalarOperandCode(operand, code) && code < scalars) {
			value = registers[IR::NumVectorRegs + code];
		}
		if (value.kind == Kind::PackedControlPoint && operand.sdwa_sel == 0u) return patch;
		return operand.sdwa_sel == 6u ? value : Address {};
	};
	const auto affine = [](uint64_t coefficient, uint64_t offset) {
		return coefficient <= UINT32_MAX && offset <= UINT32_MAX
		           ? Address {Kind::Affine, static_cast<uint32_t>(coefficient),
		                      static_cast<uint32_t>(offset)}
		           : Address {};
	};
	const auto add = [&](Address lhs, Address rhs) {
		return lhs.kind == Kind::Affine && rhs.kind == Kind::Affine
		           ? affine(uint64_t {lhs.coefficient} + rhs.coefficient,
		                    uint64_t {lhs.constant} + rhs.constant)
		           : Address {};
	};
	const auto multiply = [&](Address lhs, Address rhs) {
		if ((lhs.kind == Kind::Affine && lhs.coefficient == 0u && lhs.constant == 0u) ||
		    (rhs.kind == Kind::Affine && rhs.coefficient == 0u && rhs.constant == 0u))
			return constant(0u);
		if (lhs.kind != Kind::Affine || rhs.kind != Kind::Affine) return Address {};
		if (rhs.coefficient != 0u) std::swap(lhs, rhs);
		return rhs.coefficient == 0u ? affine(uint64_t {lhs.coefficient} * rhs.constant,
		                                      uint64_t {lhs.constant} * rhs.constant)
		                             : Address {};
	};
	const auto low24 = [&](Address value) {
		if (value.kind != Kind::Affine) return Address {};
		if (value.coefficient == 0u) return constant(value.constant & 0xffffffu);
		const uint64_t maximum = single ? 0xffu : control_points - 1u;
		return value.coefficient * maximum + value.constant <= 0xffffffu ? value : Address {};
	};
	// A branch joins its target with the fallthrough path. Definitions that differ between
	// the paths are unknown there. Loop headers repeat the walk until back edges are stable.
	std::unordered_map<uint32_t, Registers> joins, loops;
	const auto merge = [](Registers& into, const Registers& from) {
		bool changed = false;
		for (uint32_t index = 0; index < into.size(); index++) {
			if (into[index] == from[index]) continue;
			changed |= into[index] != Address {};
			into[index] = {};
		}
		return changed;
	};

	uint32_t stride = 0, patch_begin = UINT32_MAX, patch_end = 0;
	struct LocalStore {
		uint32_t data   = 0;
		uint32_t dwords = 0;
		uint64_t offset = 0;
	};
	std::map<uint32_t, LocalStore> local_stores;
	const auto                     plain_local_store = [](Opcode opcode) {
		return opcode == Opcode::DS_WRITE_B32 || opcode == Opcode::DS_WRITE_B64 ||
		       opcode == Opcode::DS_WRITE_B96 || opcode == Opcode::DS_WRITE_B128;
	};
	for (bool repeat = true; repeat;) {
		repeat    = false;
		registers = entry;
		for (const auto& inst: program.instructions) {
			if (const auto join = joins.find(inst.pc); join != joins.end()) {
				merge(registers, join->second);
				joins.erase(join);
			}
			if (const auto loop = loops.find(inst.pc); loop != loops.end())
				merge(registers, loop->second);
			if (IsDirectBranch(inst.opcode)) {
				const bool back = inst.branch_target <= inst.pc;
				const auto [join, inserted] =
				    (back ? loops : joins).try_emplace(inst.branch_target, registers);
				const bool changed = !inserted && merge(join->second, registers);
				repeat |= back && (inserted || changed);
			}
			const bool local_store  = IsDsWriteOpcode(inst.opcode);
			const bool buffer_store = inst.opcode == Opcode::BUFFER_STORE_DWORD ||
			                          inst.opcode == Opcode::BUFFER_STORE_DWORDX2 ||
			                          inst.opcode == Opcode::BUFFER_STORE_DWORDX3 ||
			                          inst.opcode == Opcode::BUFFER_STORE_DWORDX4;
			const bool control_store = !local && buffer_store &&
			                           inst.src2.kind == OperandKind::Sgpr && inst.src2.reg == 2u;
			if ((local && local_store) || control_store) {
				const auto address = read(inst.src0);
				if (address.kind != Kind::Affine) {
					EXIT("%s tessellation address is not affine at pc 0x%08x\n",
					     local ? "LS" : "HS", inst.pc);
				}
				if (static_cast<int32_t>(address.coefficient) > 0) {
					EXIT_NOT_IMPLEMENTED((address.coefficient & 3u) != 0u ||
					                     (stride != 0u && stride != address.coefficient));
					stride = address.coefficient;
					if (local && plain_local_store(inst.opcode) &&
					    inst.src1.kind == OperandKind::Vgpr) {
						local_stores[inst.pc] = {inst.src1.reg, inst.data_dwords,
						                         uint64_t {address.constant} + inst.offset};
					}
				} else if (control_store) {
					// Other HS outputs are patch constants; later patches sit lower in the ring.
					const auto begin = address.constant + inst.offset;
					patch_begin      = std::min(patch_begin, begin);
					patch_end        = std::max(patch_end, begin + 4u * inst.data_dwords);
				}
			}
			// SDWA takes no literal, so S_MOVK_I32 stages factors in SGPRs. Other writes clear
			// them; a lane mask may span two SGPRs, as in wave64.
			for (uint32_t code = 0; code < scalars; code++) {
				auto& scalar = registers[IR::NumVectorRegs + code];
				if (scalar != Address {} && CFG::MayWriteScalarRegister(inst, code, 64u))
					scalar = {};
			}
			if (uint32_t code = 0; inst.opcode == Opcode::S_MOVK_I32 &&
			                       CFG::ScalarOperandCode(inst.dst, code) && code < scalars)
				registers[IR::NumVectorRegs + code] = constant(inst.src0.value);
			// Store vdata is a source, despite occupying the decoder's dst field.
			if (local_store || buffer_store || inst.dst.kind != OperandKind::Vgpr) continue;
			const auto lhs   = read(inst.src0);
			const auto rhs   = read(inst.src1);
			const auto third = read(inst.src2);
			Address    value;
			switch (inst.opcode) {
				case Opcode::V_BFE_U32:
					if (lhs.kind == Kind::PackedControlPoint && rhs.kind == Kind::Affine &&
					    rhs.coefficient == 0u && third.kind == Kind::Affine &&
					    third.coefficient == 0u) {
						if (rhs.constant == 8u && third.constant == 5u) value = point;
						if (rhs.constant == 0u && third.constant == 8u) value = patch;
					}
					break;
				case Opcode::V_AND_B32: {
					const auto mask = lhs.kind == Kind::PackedControlPoint ? rhs
					                : rhs.kind == Kind::PackedControlPoint ? lhs
					                                                       : Address {};
					if (mask == constant(0xffu)) value = patch;
					if (mask == constant(0x1f00u)) value = multiply(point, constant(256u));
					break;
				}
				case Opcode::V_ADD_NC_U32: value = add(lhs, rhs); break;
				case Opcode::V_MUL_LO_U32: value = multiply(lhs, rhs); break;
				case Opcode::V_MUL_U32_U24: value = multiply(low24(lhs), low24(rhs)); break;
				case Opcode::V_MAD_U32_U24:
					value = add(multiply(low24(lhs), low24(rhs)), third);
					break;
				case Opcode::V_LSHL_ADD_U32:
					if (rhs.kind == Kind::Affine && rhs.coefficient == 0u && rhs.constant < 32u)
						value = add(multiply(lhs, constant(1u << rhs.constant)), third);
					break;
				case Opcode::V_LSHLREV_B32:
					if (lhs.kind == Kind::Affine && lhs.coefficient == 0u && lhs.constant < 32u)
						value = multiply(rhs, constant(1u << lhs.constant));
					break;
				case Opcode::V_SUB_NC_U32:
					if (lhs.kind == Kind::Affine && rhs.kind == Kind::Affine &&
					    lhs.constant >= rhs.constant)
						value = {Kind::Affine, lhs.coefficient - rhs.coefficient,
						         lhs.constant - rhs.constant};
					break;
				default: break;
			}
			if (inst.dst.sdwa_sel != 6u || inst.dst.op_sel || inst.dst.omod || inst.dst.clamp ||
			    inst.dst.dpp)
				value = {};
			for (uint32_t index = 0;
			     index < std::max(inst.data_dwords, 1u) && inst.dst.reg + index < IR::NumVectorRegs;
			     index++) {
				registers[inst.dst.reg + index] = {};
			}
			registers.at(inst.dst.reg) = value;
		}
	}
	EXIT_NOT_IMPLEMENTED(!joins.empty() || stride == 0u);
	(local ? info.ls_stride : info.hs_stride) = stride;
	if (local) {
		constexpr uint32_t HullEntryVgprs  = 2;
		constexpr uint32_t WideDestination = 2;
		constexpr uint32_t ExecCode        = 126;
		constexpr uint32_t AllLanes        = UINT32_MAX;
		struct Mask {
			bool               full = false;
			std::set<uint32_t> saved;
		};
		const auto meet = [](const Mask& lhs, const Mask& rhs) {
			Mask result {lhs.full && rhs.full, {}};
			std::ranges::set_intersection(lhs.saved, rhs.saved,
			                              std::inserter(result.saved, result.saved.end()));
			return result;
		};
		const auto&              code    = program.instructions;
		const auto               handoff = code.back().pc;
		const auto               guard   = std::ranges::find_if(code, [&](const Instruction& inst) {
			return inst.opcode == Opcode::S_CBRANCH_EXECZ && inst.branch_target == handoff;
		});
		std::map<uint32_t, Mask> pending;
		std::optional<Mask>      mask = Mask {guard == code.end(), {}};
		std::set<uint32_t>       covered;
		uint32_t                 skipped      = 0;
		bool                     unstructured = false;
		for (const auto& inst: code) {
			if (auto join = pending.extract(inst.pc))
				mask = mask ? meet(*mask, join.mapped()) : join.mapped();
			if (guard != code.end() && inst.pc == guard->pc) {
				mask = Mask {true, {}};
				continue;
			}
			if (!mask) continue;
			if (IsDsWriteOpcode(inst.opcode) && mask->full && inst.pc >= skipped)
				covered.insert(inst.pc);
			unstructured |= (inst.pc != handoff && (inst.opcode == Opcode::S_SETPC_B64 ||
			                                        inst.opcode == Opcode::S_SWAPPC_B64)) ||
			                (IsDirectBranch(inst.opcode) && inst.branch_target <= inst.pc);
			if (IsDirectBranch(inst.opcode)) {
				if (inst.opcode != Opcode::S_CBRANCH_EXECZ || !mask->full)
					skipped = std::max(skipped, inst.branch_target);
				if (auto [target, inserted] = pending.try_emplace(inst.branch_target, *mask);
				    !inserted)
					target->second = meet(target->second, *mask);
			}
			if (inst.opcode == Opcode::S_BRANCH || inst.opcode == Opcode::S_ENDPGM) {
				mask.reset();
				continue;
			}
			const auto saved = [&](const Operand& operand) {
				uint32_t source = 0;
				return CFG::ScalarOperandCode(operand, source) && mask->saved.contains(source);
			};
			const bool saveexec    = inst.opcode == Opcode::S_AND_SAVEEXEC_B32 ||
			                         inst.opcode == Opcode::S_AND_SAVEEXEC_B64 ||
			                         inst.opcode == Opcode::S_ANDN1_SAVEEXEC_B32 ||
			                         inst.opcode == Opcode::S_ANDN1_SAVEEXEC_B64 ||
			                         inst.opcode == Opcode::S_ORN2_SAVEEXEC_B32 ||
			                         inst.opcode == Opcode::S_ORN2_SAVEEXEC_B64;
			uint32_t   destination = 0;
			const bool scalar_dst  = CFG::ScalarOperandCode(inst.dst, destination);
			const bool exec_dst =
			    scalar_dst && (destination == ExecCode || destination == ExecCode + 1u);
			const bool to_exec =
			    exec_dst && destination == ExecCode && inst.data_dwords == WideDestination;
			const bool restores =
			    to_exec &&
			    ((inst.opcode == Opcode::S_MOV_B64 &&
			      ((inst.src0.kind == OperandKind::IntegerInlineConstant &&
			        inst.src0.value == AllLanes) ||
			       saved(inst.src0))) ||
			     (inst.opcode == Opcode::S_OR_B64 && (saved(inst.src0) || saved(inst.src1))));
			const bool saves = mask->full && inst.data_dwords == WideDestination &&
			                   (saveexec || (inst.opcode == Opcode::S_MOV_B64 &&
			                                 inst.src0.kind == OperandKind::ExecLo));
			std::erase_if(mask->saved, [&](uint32_t saved_code) {
				return CFG::MayWriteScalarRegister(inst, saved_code, 64u) ||
				       CFG::MayWriteScalarRegister(inst, saved_code + 1u, 64u);
			});
			if (saves && scalar_dst && !exec_dst) mask->saved.insert(destination);
			if (restores) {
				mask->full = true;
			} else if (saveexec || CFG::MayWriteScalarRegister(inst, ExecCode, 64u) ||
			           CFG::MayWriteScalarRegister(inst, ExecCode + 1u, 64u)) {
				mask->full = false;
			}
		}
		if (unstructured) covered.clear();
		std::map<uint32_t, uint32_t> carried;
		const auto                   prologue_end = guard == code.end() ? 0u : guard->pc;
		for (const auto& [pc, store]: local_stores) {
			if (!covered.contains(pc)) continue;
			const auto overwritten = [&](uint32_t reg) {
				return std::ranges::any_of(program.instructions, [&](const Instruction& inst) {
					const auto names = [&](const Operand& operand) {
						return operand.kind == OperandKind::Vgpr && operand.reg <= reg &&
						       reg < operand.reg + std::max(inst.data_dwords, WideDestination);
					};
					const bool prologue = inst.pc < prologue_end;
					return (inst.pc > pc || prologue) && !IsDsWriteOpcode(inst.opcode) &&
					       (inst.opcode == Opcode::V_MOVRELD_B32 || names(inst.dst) ||
					        (prologue && (names(inst.src0) || names(inst.src1) ||
					                      names(inst.src2) || names(inst.src3))));
				});
			};
			const auto clobbered = [&](uint64_t offset) {
				return std::ranges::any_of(code, [&](const Instruction& inst) {
					if (inst.pc <= pc || !IsDsWriteOpcode(inst.opcode)) return false;
					const auto other = local_stores.find(inst.pc);
					if (other == local_stores.end()) return true;
					const auto end = other->second.offset + 4u * other->second.dwords;
					return end > stride || (other->second.offset < offset + 4u && offset < end);
				});
			};
			for (uint32_t index = 0; index < store.dwords; index++) {
				const auto reg    = store.data + index;
				const auto offset = store.offset + 4u * index;
				if (reg >= HullEntryVgprs && reg < IR::NumVectorRegs && offset + 4u <= stride &&
				    !overwritten(reg) && !clobbered(offset))
					carried[reg] = static_cast<uint32_t>(offset);
			}
		}
		info.carried.clear();
		for (const auto& [vgpr, offset]: carried) {
			info.carried.push_back({vgpr, offset});
		}
	}
	if (patch_end != 0u) {
		EXIT_NOT_IMPLEMENTED(patch_begin < stride * control_points);
		info.patch_base = patch_begin;
		info.patch_size = patch_end - patch_begin;
	}
}

const IR::Inst* TessellationBufferBase(const IR::Inst& inst) {
	if (IR::BufferAccessOf(inst.GetOpcode()) == IR::BufferAccess::None || inst.NumArgs() <= 3u)
		return nullptr;
	const auto* base = inst.Arg(3).Resolve().TryInstruction();
	return base != nullptr && base->GetOpcode() == IR::ValueOpcode::TessellationBase ? base
	                                                                                 : nullptr;
}

// Whether an access predicate, possibly a conjunction of EXEC masks, implies a condition.
bool Implies(IR::Value predicate, IR::Value condition) {
	predicate = predicate.Resolve();
	if (predicate == condition.Resolve()) return true;
	const auto* inst = predicate.TryInstruction();
	return inst != nullptr && inst->GetOpcode() == IR::ValueOpcode::LogicalAnd &&
	       (Implies(inst->Arg(0), condition) || Implies(inst->Arg(1), condition));
}

IR::Value ActiveAddress(IR::Block& block, IR::Block::iterator before, IR::Value value,
                        IR::Value predicate, std::unordered_map<IR::Inst*, IR::Value>& resolved) {
	using namespace IR;
	value        = value.Resolve();
	auto* source = value.TryInstruction();
	if (source == nullptr) return value;
	if (const auto found = resolved.find(source); found != resolved.end()) return found->second;
	if (source->GetOpcode() == ValueOpcode::SelectU32) {
		return Implies(predicate, source->Arg(0))
		           ? ActiveAddress(block, before, source->Arg(1), predicate, resolved)
		           : value;
	}
	// Pure address arithmetic that stays behind EXEC selects; mul24 lowers to IMul32 of BFEs.
	const auto opcode = source->GetOpcode();
	if (opcode != ValueOpcode::IAdd32 && opcode != ValueOpcode::ISub32 &&
	    opcode != ValueOpcode::IMul32 && opcode != ValueOpcode::BitFieldUExtract)
		return value;
	std::array<Value, 3> args;
	bool                 changed = false;
	for (size_t index = 0; index < source->NumArgs(); index++) {
		args[index] = ActiveAddress(block, before, source->Arg(index), predicate, resolved);
		changed |= args[index] != source->Arg(index).Resolve();
	}
	if (changed) {
		const auto flags = source->Flags<uint64_t>();
		const auto copy =
		    source->NumArgs() == 2u
		        ? block.PrependNewInst(before, opcode, {args[0], args[1]}, flags)
		        : block.PrependNewInst(before, opcode, {args[0], args[1], args[2]}, flags);
		value = Value(&*copy);
	}
	resolved.emplace(source, value);
	return value;
}

constexpr uint32_t WordBytes   = sizeof(uint32_t);
constexpr uint32_t WaveSize    = 64;
constexpr uint32_t ScalarCodes = 128;
constexpr uint32_t VgprCode    = 256;
constexpr uint32_t VccCode     = 106;
constexpr uint32_t M0Code      = 124;
constexpr uint32_t ExecCode    = 126;

using RegisterSet = std::bitset<VgprCode + IR::NumVectorRegs>;

struct RegisterAccess {
	RegisterSet reads;
	RegisterSet writes;
};

bool ResetsExec(const Decoder::Instruction& inst) {
	return inst.opcode == Decoder::Opcode::S_MOV_B64 &&
	       inst.dst.kind == Decoder::OperandKind::ExecLo &&
	       inst.src0.kind == Decoder::OperandKind::IntegerInlineConstant &&
	       inst.src0.signed_val == -1;
}

bool WideScalarSource(Decoder::Opcode opcode, uint32_t index) {
	using Decoder::Opcode;
	switch (opcode) {
		case Opcode::S_CSELECT_B64:
		case Opcode::S_AND_B64:
		case Opcode::S_OR_B64:
		case Opcode::S_XOR_B64:
		case Opcode::S_ANDN2_B64:
		case Opcode::S_ORN2_B64:
		case Opcode::S_NAND_B64:
		case Opcode::S_NOR_B64:
		case Opcode::S_XNOR_B64:
		case Opcode::S_CMP_EQ_U64:
		case Opcode::S_CMP_LG_U64: return true;
		case Opcode::S_MOV_B64:
		case Opcode::S_CMOV_B64:
		case Opcode::S_NOT_B64:
		case Opcode::S_WQM_B64:
		case Opcode::S_BREV_B64:
		case Opcode::S_BCNT0_I32_B64:
		case Opcode::S_BCNT1_I32_B64:
		case Opcode::S_FF0_I32_B64:
		case Opcode::S_FF1_I32_B64:
		case Opcode::S_FLBIT_I32_B64:
		case Opcode::S_FLBIT_I32_I64:
		case Opcode::S_AND_SAVEEXEC_B64:
		case Opcode::S_ORN2_SAVEEXEC_B64:
		case Opcode::S_ANDN1_SAVEEXEC_B64:
		case Opcode::S_QUADMASK_B64:
		case Opcode::S_SETPC_B64:
		case Opcode::S_SWAPPC_B64:
		case Opcode::S_LSHL_B64:
		case Opcode::S_LSHR_B64:
		case Opcode::S_ASHR_I64:
		case Opcode::S_BFE_U64:
		case Opcode::S_BITCMP0_B64:
		case Opcode::S_BITCMP1_B64: return index == 0u;
		default: return false;
	}
}

bool WideVectorResult(Decoder::Opcode opcode) {
	using Decoder::Opcode;
	switch (opcode) {
		case Opcode::V_CVT_F64_I32:
		case Opcode::V_CVT_F64_F32:
		case Opcode::V_CVT_F64_U32:
		case Opcode::V_RCP_F64:
		case Opcode::V_FRACT_F64:
		case Opcode::V_TRUNC_F64:
		case Opcode::V_CEIL_F64:
		case Opcode::V_FLOOR_F64:
		case Opcode::V_MAD_U64_U32:
		case Opcode::V_FMA_F64:
		case Opcode::V_ADD_F64:
		case Opcode::V_MUL_F64:
		case Opcode::V_MIN_F64:
		case Opcode::V_MAX_F64:
		case Opcode::V_LSHLREV_B64:
		case Opcode::V_LSHRREV_B64:
		case Opcode::V_ASHRREV_I64: return true;
		default: return false;
	}
}

bool WideVectorSource(Decoder::Opcode opcode, uint32_t index) {
	using Decoder::Opcode;
	if ((opcode >= Opcode::V_CMP_F_F64 && opcode <= Opcode::V_CMPX_TRU_F64) ||
	    (opcode >= Opcode::V_CMP_F_I64 && opcode <= Opcode::V_CMPX_T_U64))
		return true;
	switch (opcode) {
		case Opcode::V_CVT_F32_F64:
		case Opcode::V_RCP_F64:
		case Opcode::V_FRACT_F64:
		case Opcode::V_TRUNC_F64:
		case Opcode::V_CEIL_F64:
		case Opcode::V_FLOOR_F64:
		case Opcode::V_FMA_F64:
		case Opcode::V_ADD_F64:
		case Opcode::V_MUL_F64:
		case Opcode::V_MIN_F64:
		case Opcode::V_MAX_F64: return true;
		case Opcode::V_LSHLREV_B64:
		case Opcode::V_LSHRREV_B64:
		case Opcode::V_ASHRREV_I64: return index == 1u;
		case Opcode::V_MAD_U64_U32: return index == 2u;
		default: return false;
	}
}

bool StoresData(Decoder::Opcode opcode) {
	using Decoder::Opcode;
	return (opcode >= Opcode::BUFFER_STORE_FORMAT_X &&
	        opcode <= Opcode::BUFFER_STORE_FORMAT_D16_XYZW) ||
	       (opcode >= Opcode::BUFFER_STORE_BYTE && opcode <= Opcode::BUFFER_STORE_DWORDX4) ||
	       (opcode >= Opcode::TBUFFER_STORE_FORMAT_X &&
	        opcode <= Opcode::TBUFFER_STORE_FORMAT_XYZW) ||
	       (opcode >= Opcode::FLAT_STORE_BYTE && opcode <= Opcode::FLAT_STORE_DWORDX4) ||
	       opcode == Opcode::IMAGE_STORE || opcode == Opcode::IMAGE_STORE_MIP;
}

bool AtomicData(Decoder::Opcode opcode) {
	using Decoder::Opcode;
	return (opcode >= Opcode::BUFFER_ATOMIC_SWAP && opcode <= Opcode::BUFFER_ATOMIC_FMAX) ||
	       (opcode >= Opcode::IMAGE_ATOMIC_SWAP && opcode <= Opcode::IMAGE_ATOMIC_FMAX);
}

bool DsReturnsData(Decoder::Opcode opcode) {
	using Decoder::Opcode;
	switch (opcode) {
		case Opcode::DS_ADD_U32:
		case Opcode::DS_ADD_U64:
		case Opcode::DS_SUB_U32:
		case Opcode::DS_INC_U32:
		case Opcode::DS_DEC_U32:
		case Opcode::DS_MIN_I32:
		case Opcode::DS_MAX_I32:
		case Opcode::DS_MIN_U32:
		case Opcode::DS_MAX_U32:
		case Opcode::DS_AND_B32:
		case Opcode::DS_OR_B32:
		case Opcode::DS_OR_B64:
		case Opcode::DS_XOR_B32:
		case Opcode::DS_MSKOR_B32:
		case Opcode::DS_MIN_F32:
		case Opcode::DS_MAX_F32:
		case Opcode::DS_WRITE_ADDTID_B32: return false;
		default: return !Decoder::IsDsWriteOpcode(opcode);
	}
}

RegisterAccess AccessOf(const Decoder::Instruction& inst) {
	using namespace Decoder;
	constexpr uint32_t LaneMaskDwords = WaveSize / 32u;
	constexpr uint32_t AddressDwords  = 2;
	constexpr uint32_t BufferDwords   = 4;
	constexpr uint32_t ImageDwords    = 8;
	constexpr uint32_t SamplerDwords  = 4;
	constexpr uint32_t ScratchSegment = 1;
	constexpr uint32_t PairedChannels = 3;
	constexpr uint32_t NsaAddresses   = 4;
	RegisterAccess     access;
	const auto         mark = [](RegisterSet& set, const Operand& operand, uint32_t count) {
		uint32_t code = 0;
		if (operand.kind == OperandKind::Vgpr) {
			code = VgprCode + operand.reg;
		} else if (!CFG::ScalarOperandCode(operand, code)) {
			return;
		}
		const uint32_t limit = code < VgprCode ? ScalarCodes : static_cast<uint32_t>(set.size());
		for (const uint32_t end = std::min(code + count, limit); code < end; code++)
			set.set(code);
	};
	const std::array sources {&inst.src0, &inst.src1, &inst.src2, &inst.src3};
	const auto       read_sources = [&](const auto& width) {
		for (uint32_t index = 0; index < std::min<size_t>(inst.src_count, sources.size()); index++)
			mark(access.reads, *sources[index], width(index));
	};
	const auto read_vcc = [&] {
		for (uint32_t index = 0; index < LaneMaskDwords; index++)
			access.reads.set(VccCode + index);
	};
	const bool     data = StoresData(inst.opcode) || AtomicData(inst.opcode);
	const uint32_t loaded =
	    StoresData(inst.opcode) || (AtomicData(inst.opcode) && !inst.glc) ? 0u : inst.data_dwords;
	uint32_t written = 0;
	switch (inst.family) {
		case Family::SOP1:
		case Family::SOP2:
		case Family::SOPK:
		case Family::SOPC:
			read_sources(
			    [&](uint32_t index) { return WideScalarSource(inst.opcode, index) ? 2u : 1u; });
			break;
		case Family::SOPP:
			if (inst.opcode == Opcode::S_CBRANCH_VCCZ || inst.opcode == Opcode::S_CBRANCH_VCCNZ)
				read_vcc();
			break;
		case Family::VOP1:
		case Family::VOP2:
		case Family::VOP3:
		case Family::VOP3P:
		case Family::VOPC:
		case Family::VINTRP: {
			const bool relative = inst.opcode == Opcode::V_MOVRELS_B32;
			const bool lane_mask =
			    inst.opcode == Opcode::V_CNDMASK_B32 || inst.opcode == Opcode::V_ADDC_U32 ||
			    inst.opcode == Opcode::V_SUB_CO_CI_U32 || inst.opcode == Opcode::V_SUBREV_CO_CI_U32;
			read_sources([&](uint32_t index) {
				return relative                               ? IR::NumVectorRegs
				       : WideVectorSource(inst.opcode, index) ? 2u
				       : lane_mask && index == 2u             ? LaneMaskDwords
				                                              : 1u;
			});
			if (inst.opcode == Opcode::V_CNDMASK_B32 && inst.src_count < 3u) read_vcc();
			if (inst.opcode == Opcode::V_MAC_F32 || inst.opcode == Opcode::V_FMAC_F32 ||
			    inst.opcode == Opcode::V_FMAC_F16 || inst.opcode == Opcode::V_PK_FMAC_F16)
				mark(access.reads, inst.dst, 1u);
			if (relative || inst.opcode == Opcode::V_MOVRELD_B32) access.reads.set(M0Code);
			written = inst.opcode == Opcode::V_MOVRELD_B32 ? IR::NumVectorRegs
			          : WideVectorResult(inst.opcode)      ? 2u
			                                               : 1u;
			break;
		}
		case Family::SMEM:
			if (inst.src_count != 0u) {
				const bool buffer = inst.opcode >= Opcode::S_BUFFER_LOAD_DWORD &&
				                    inst.opcode <= Opcode::S_BUFFER_LOAD_DWORDX16;
				mark(access.reads, inst.src0, buffer ? BufferDwords : AddressDwords);
				mark(access.reads, inst.src1, 1u);
			}
			break;
		case Family::MUBUF:
		case Family::MTBUF:
			mark(access.reads, inst.dst,
			     data ? inst.data_dwords * (inst.opcode == Opcode::BUFFER_ATOMIC_CMPSWAP ? 2u : 1u)
			          : 0u);
			mark(access.reads, inst.src0, (inst.idxen ? 1u : 0u) + (inst.offen ? 1u : 0u));
			mark(access.reads, inst.src1, BufferDwords);
			mark(access.reads, inst.src2, 1u);
			written = loaded;
			break;
		case Family::FLAT:
			mark(access.reads, inst.dst, data ? inst.data_dwords : 0u);
			if (inst.memory_segment == ScratchSegment) {
				mark(access.reads, inst.src1.kind == OperandKind::Vgpr ? inst.src0 : inst.src1, 1u);
			} else {
				mark(access.reads, inst.src0, 1u);
				mark(access.reads, inst.src1,
				     inst.src1.kind == OperandKind::Vgpr ? 1u : AddressDwords);
			}
			written = loaded;
			break;
		case Family::MIMG: {
			const bool bvh = inst.opcode == Opcode::IMAGE_BVH_INTERSECT_RAY ||
			                 inst.opcode == Opcode::IMAGE_BVH8_INTERSECT_RAY;
			const auto addresses =
			    bvh ? 1u
			        : ImageAddressDwordCount(inst.image_sample_flags, inst.image_dimension,
			                                 inst.image_address_components);
			const auto separate =
			    std::min(inst.image_nsa_dwords * NsaAddresses, MaxImageNsaAddressComponents);
			mark(access.reads, inst.dst, data ? inst.data_dwords : 0u);
			for (uint32_t index = 0; index < addresses; index++) {
				auto address = inst.src0;
				address.reg = index != 0u && index - 1u < separate ? inst.image_nsa_addr[index - 1u]
				                                                   : inst.src0.reg + index;
				mark(access.reads, address, 1u);
			}
			mark(access.reads, inst.src1, inst.image_r128 ? BufferDwords : ImageDwords);
			if (inst.opcode == Opcode::IMAGE_SAMPLE || inst.opcode == Opcode::IMAGE_GATHER4 ||
			    inst.opcode == Opcode::IMAGE_GET_LOD)
				mark(access.reads, inst.src2, SamplerDwords);
			written = loaded;
			break;
		}
		case Family::DS: {
			const bool paired =
			    inst.opcode == Opcode::DS_WRITE2_B32 || inst.opcode == Opcode::DS_WRITE2ST64_B32 ||
			    inst.opcode == Opcode::DS_WRITE2_B64 || inst.opcode == Opcode::DS_WRITE2ST64_B64;
			const bool stack = inst.opcode == Opcode::DS_BVH_STACK_PUSH8_POP1_RTN_B32;
			const auto width = paired ? inst.data_dwords / 2u : stack ? 1u : inst.data_dwords;
			if (inst.opcode == Opcode::DS_WRITE_ADDTID_B32) {
				mark(access.reads, inst.src1, 1u);
			} else {
				read_sources([&](uint32_t index) { return index == 0u ? 1u : width; });
			}
			if (inst.gds || inst.opcode == Opcode::DS_WRITE_ADDTID_B32 ||
			    inst.opcode == Opcode::DS_READ_ADDTID_B32)
				access.reads.set(M0Code);
			if (stack) mark(access.writes, inst.src0, 1u);
			written = DsReturnsData(inst.opcode) ? inst.data_dwords : 0u;
			break;
		}
		case Family::EXP:
			for (uint32_t index = 0; index < sources.size(); index++) {
				const auto channels = inst.exp.compr ? PairedChannels << (2u * index) : 1u << index;
				mark(access.reads, *sources[index], (inst.exp.en & channels) != 0u ? 1u : 0u);
			}
			break;
		default: break;
	}
	if (inst.dst.kind == OperandKind::Vgpr) mark(access.writes, inst.dst, written);
	for (uint32_t code = 0; code < ScalarCodes; code++) {
		if (CFG::MayWriteScalarRegister(inst, code, WaveSize)) access.writes.set(code);
	}
	for (auto* set: {&access.reads, &access.writes}) {
		set->reset(ExecCode);
		set->reset(ExecCode + 1u);
	}
	return access;
}

std::optional<uint32_t> FindMergedHullJoin(const Decoder::Program& local,
                                           const Decoder::Program& control) {
	using namespace Decoder;
	const auto& code  = local.instructions;
	const auto  guard = std::ranges::find_if(
	    code, [](const Instruction& inst) { return IsDirectBranch(inst.opcode); });
	if (guard == code.end() || guard->opcode != Opcode::S_CBRANCH_EXECZ ||
	    guard->branch_target != code.back().pc) {
		return std::nullopt;
	}
	const auto prologue = local.code.first(guard->pc / WordBytes);
	const auto join     = std::ranges::find(control.instructions, guard->pc, &Instruction::pc);
	if (join == control.instructions.end() || !ResetsExec(*join) ||
	    !std::ranges::equal(prologue, control.code.first(prologue.size()))) {
		return std::nullopt;
	}
	return guard->pc;
}

std::optional<LocalRegisterRead> FindLocalRead(const Decoder::Program&            local,
                                               const Decoder::Program&            control,
                                               const ShaderTessellationInputInfo& info) {
	const auto join = FindMergedHullJoin(local, control);
	if (!join) return std::nullopt;
	const auto  handoff = local.instructions.back().pc;
	RegisterSet tracked;
	for (const auto& inst: local.instructions) {
		if (inst.pc > *join && inst.pc < handoff) tracked |= AccessOf(inst).writes;
	}
	if (info.input_control_points == info.output_control_points) {
		for (const auto& carry: info.carried) {
			tracked.reset(VgprCode + carry.vgpr);
		}
	}
	if (tracked.none()) return std::nullopt;
	const auto                  graph = CFG::BuildGraph(control);
	std::vector<RegisterAccess> accesses;
	std::ranges::transform(control.instructions, std::back_inserter(accesses), AccessOf);
	const auto index_of = [&](uint32_t id) {
		return static_cast<size_t>(graph.FindBlock(id) - graph.blocks.data());
	};
	std::vector<RegisterSet> exposed(graph.blocks.size());
	const auto               walk = [&](size_t block, const auto& visit) {
		auto state = exposed[block];
		for (auto index = graph.blocks[block].inst_begin; index < graph.blocks[block].inst_end;
		     index++) {
			if (control.instructions[index].pc < *join) continue;
			visit(index, state);
			state &= ~accesses[index].writes;
		}
		return state;
	};
	const auto entry = index_of(graph.entry_block);
	exposed[entry]   = tracked;
	for (std::vector pending {entry}; !pending.empty();) {
		const auto block = pending.back();
		pending.pop_back();
		const auto state = walk(block, [](uint32_t, const RegisterSet&) {});
		for (const auto successor: graph.blocks[block].successors) {
			const auto next = index_of(successor);
			if ((state & ~exposed[next]).none()) continue;
			exposed[next] |= state;
			pending.push_back(next);
		}
	}
	std::optional<LocalRegisterRead> read;
	for (size_t block = 0; block < graph.blocks.size() && !read; block++) {
		walk(block, [&](uint32_t index, const RegisterSet& state) {
			const auto hit = state & accesses[index].reads;
			for (uint32_t operand = 0; operand < hit.size() && !read; operand++) {
				if (hit[operand])
					read = LocalRegisterRead {operand,
					                          control.instructions[index].pc - *join + handoff};
			}
		});
	}
	return read;
}

} // namespace

MergedHullHalves SplitMergedHullProgram(std::span<const uint32_t> code) {
	using Decoder::Opcode;
	constexpr uint32_t MergedStageHandoff = 0xbe802006u;
	Decoder::Program   program;
	Decoder::DecodeProgram(code, program);
	const auto& instructions = program.instructions;
	const auto  guard = std::ranges::find_if(instructions, [](const Decoder::Instruction& inst) {
		return Decoder::IsDirectBranch(inst.opcode) || inst.opcode == Opcode::S_ENDPGM;
	});
	if (guard == instructions.end() || guard->opcode != Opcode::S_CBRANCH_EXECZ ||
	    guard->branch_target <= guard->pc) {
		EXIT("merged LS+HS program has no EXEC guard before its LS part\n");
	}
	const auto  join         = guard->branch_target;
	const auto& last         = instructions.back();
	const auto  end          = last.pc + last.word_count * WordBytes;
	const auto  crosses_join = [join](const Decoder::Instruction& inst) {
		const bool local = inst.pc < join;
		return inst.opcode == Opcode::S_GETPC_B64 || inst.opcode == Opcode::S_SETPC_B64 ||
		       inst.opcode == Opcode::S_SWAPPC_B64 || (local && inst.opcode == Opcode::S_ENDPGM) ||
		       (Decoder::IsDirectBranch(inst.opcode) &&
		        (local ? inst.branch_target > join : inst.branch_target < join));
	};
	const auto resets_exec = [join](const Decoder::Instruction& inst) {
		return inst.pc == join && ResetsExec(inst);
	};
	if (std::ranges::none_of(instructions, resets_exec) ||
	    std::ranges::any_of(instructions, crosses_join)) {
		EXIT("merged LS+HS program cannot be split at 0x%x\n", join);
	}
	const auto       prologue     = code.first(guard->pc / WordBytes);
	const auto       local_part   = code.first(join / WordBytes);
	const auto       control_part = code.subspan(join / WordBytes, (end - join) / WordBytes);
	MergedHullHalves halves;
	halves.local.assign(local_part.begin(), local_part.end());
	halves.local.push_back(MergedStageHandoff);
	halves.control.assign(prologue.begin(), prologue.end());
	halves.control.insert(halves.control.end(), control_part.begin(), control_part.end());
	return halves;
}

std::optional<LocalRegisterRead> FindLocalRegisterRead(std::span<const uint32_t>          local,
                                                       std::span<const uint32_t>          control,
                                                       const ShaderTessellationInputInfo& info) {
	Decoder::Program control_program;
	Decoder::DecodeProgram(control, control_program);
	return FindLocalRead(Decoder::DecodeFrontProgram(local), control_program, info);
}

void AnalyzeTessellationPrograms(std::span<const uint32_t> local, std::span<const uint32_t> control,
                                 ShaderTessellationInputInfo& info) {
	const auto       local_program = Decoder::DecodeFrontProgram(local);
	Decoder::Program control_program;
	Decoder::DecodeProgram(control, control_program);
	ReflectTessellationLayout(local_program, true, info);
	if (!FindMergedHullJoin(local_program, control_program)) info.carried.clear();
	if (const auto read = FindLocalRead(local_program, control_program, info)) {
		Decoder::Operand operand;
		Decoder::DecodeScalarSource(read->operand, read->pc, operand);
		EXIT("HS part of the merged LS+HS program reads %s, written by its LS part, at pc 0x%x\n",
		     Decoder::OperandToString(operand).c_str(), read->pc);
	}
	ReflectTessellationLayout(control_program, false, info);
	LOGF("Tessellation interface: input_cp=%u output_cp=%u ls_stride=%u hs_stride=%u "
	     "patch_base=0x%x patch_size=%u\n",
	     info.input_control_points, info.output_control_points, info.ls_stride, info.hs_stride,
	     info.patch_base, info.patch_size);
}

void LowerTessellationMemory(IR::Program& program, const CompileOptions& options) {
	using namespace IR;
	if (options.stage != ShaderType::Local && options.stage != ShaderType::TessellationControl &&
	    options.stage != ShaderType::TessellationEvaluation) {
		return;
	}
	const auto& tess = options.input_info.vertex->tess;
	// Ring addresses can reuse data VGPRs. Their inactive values are irrelevant to
	// a store guarded by the same EXEC predicate, but must remain intact elsewhere.
	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			if (TessellationBufferBase(*it) == nullptr) continue;
			std::unordered_map<Inst*, Value> resolved;
			it->SetArg(
			    2, ActiveAddress(*block, it, it->Arg(2), it->Arg(it->NumArgs() - 1u), resolved));
		}
	}
	ConstantPropagationPass(program.blocks, program.wave_size);
	uint32_t reads = 0, writes = 0, factors = 0, patches = 0;
	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			auto&      inst   = *it;
			const auto shared = SharedAccessOf(inst.GetOpcode());
			const auto buffer = BufferAccessOf(inst.GetOpcode());
			if (shared == SharedAccess::None && buffer == BufferAccess::None) {
				continue;
			}
			const auto&           memory = program.memory_info.at(inst.Flags<MemoryFlags>().index);
			bool                  write  = false;
			uint32_t              components = 0;
			TessellationAttribute kind;
			Value                 address, predicate;
			if (shared != SharedAccess::None && memory.kind == ResourceKind::Lds) {
				write = shared == SharedAccess::Write;
				EXIT_NOT_IMPLEMENTED(memory.data_bits != 32u ||
				                     (options.stage == ShaderType::Local
				                          ? !write
				                          : options.stage != ShaderType::TessellationControl ||
				                                shared != SharedAccess::Read));
				kind       = write ? TessellationAttribute::LocalOutput
				                   : TessellationAttribute::ControlInput;
				components = SharedComponentCount(inst.GetOpcode());
				address    = inst.Arg(0);
				predicate  = inst.Arg(inst.NumArgs() - 1u);
			} else if (buffer != BufferAccess::None && memory.kind == ResourceKind::Buffer) {
				const auto* base = TessellationBufferBase(inst);
				if (base == nullptr) {
					continue;
				}
				EXIT_NOT_IMPLEMENTED(memory.data_bits != 32u || memory.formatted || memory.idxen ||
				                     !memory.offen || buffer == BufferAccess::Atomic);
				write      = buffer == BufferAccess::Write;
				components = BufferComponentCount(inst.GetOpcode());
				address    = inst.Arg(2).Resolve();
				predicate  = inst.Arg(inst.NumArgs() - 1u);
				if (base->Arg(0).U32() == 1u) {
					EXIT_NOT_IMPLEMENTED(!write ||
					                     options.stage != ShaderType::TessellationControl);
					kind = TessellationAttribute::Factor;
					factors += components;
				} else {
					// After its barrier, the HS may read back outputs of other control points.
					const bool output = options.stage == ShaderType::TessellationControl;
					EXIT_NOT_IMPLEMENTED(
					    !output && (write || options.stage != ShaderType::TessellationEvaluation));
					kind = output ? TessellationAttribute::ControlOutput
					              : TessellationAttribute::EvaluationInput;
					if (address.IsImmediate() &&
					    address.U32() >= tess.hs_stride * tess.output_control_points) {
						const auto begin = address.U32() + memory.offset;
						EXIT_NOT_IMPLEMENTED(begin < tess.patch_base ||
						                     begin + 4u * components >
						                         tess.patch_base + tess.patch_size);
						kind = output ? TessellationAttribute::PatchOutput
						              : TessellationAttribute::PatchInput;
						// HS read-backs must not hide misplaced patch stores from the check below.
						if (write || !output) patches += components;
					}
				}
			} else {
				continue;
			}
			const auto emit = [&](ValueOpcode opcode, std::initializer_list<Value> args) {
				return Value(&*block->PrependNewInst(it, opcode, args));
			};
			std::array<Value, 4> values;
			for (uint32_t component = 0; component < components; component++) {
				const auto offset = memory.offset + 4u * component;
				const auto byte_address =
				    offset == 0u ? address : emit(ValueOpcode::IAdd32, {address, Value(offset)});
				if (write) {
					Value data = shared != SharedAccess::None ? inst.Arg(component + 1u)
					             : components == 1u
					                 ? inst.Arg(4)
					                 : emit(components == 2u   ? ValueOpcode::CompositeExtractU32x2
					                        : components == 3u ? ValueOpcode::CompositeExtractU32x3
					                                           : ValueOpcode::CompositeExtractU32x4,
					                        {inst.Arg(4), Value(component)});
					emit(ValueOpcode::SetTessellationAttribute,
					     {Value(static_cast<uint32_t>(kind)), byte_address, data, predicate});
					writes++;
				} else {
					values[component] =
					    emit(ValueOpcode::GetTessellationAttribute,
					         {Value(static_cast<uint32_t>(kind)), byte_address, predicate});
					reads++;
				}
			}
			if (!write) {
				Value replacement = values[0];
				if (components == 2u)
					replacement =
					    emit(ValueOpcode::CompositeConstructU32x2, {values[0], values[1]});
				if (components == 3u)
					replacement = emit(ValueOpcode::CompositeConstructU32x3,
					                   {values[0], values[1], values[2]});
				if (components == 4u)
					replacement = emit(ValueOpcode::CompositeConstructU32x4,
					                   {values[0], values[1], values[2], values[3]});
				inst.ReplaceUsesWith(replacement);
			}
			inst.Invalidate();
		}
	}
	ConstantPropagationPass(program.blocks, program.wave_size);
	RemoveIdentities(program);
	EliminateDeadCode(program.blocks);
	// Patch constant stores whose EXEC selects were not stripped would land in control points.
	EXIT_NOT_IMPLEMENTED(options.stage == ShaderType::TessellationControl &&
	                     tess.patch_size != 0u && patches == 0u);
	LOGF("%s tessellation lowering: reads=%u writes=%u factors=%u patches=%u\n",
	     options.stage == ShaderType::Local                 ? "LS"
	     : options.stage == ShaderType::TessellationControl ? "HS"
	                                                       : "TES",
	     reads, writes, factors, patches);
}

} // namespace Libs::Graphics::ShaderRecompiler

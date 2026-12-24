#include "graphics/shader/recompiler/ShaderCalls.h"

#include "common/assert.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/frontend/translate/Translator.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ConstantPropagation.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "graphics/shader/recompiler/ir/passes/SsaRewrite.h"

#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler {

namespace {

constexpr size_t MaxTableFunctions = 256; // Linked per table call site.
// Larger tables are read in part; longer functions are not leaves this linker takes.
constexpr uint64_t MaxTableBytes    = 1ull << 20u;
constexpr uint32_t MaxFunctionWords = 1u << 16u;

// LDS accesses to the word of the lane alone, where a compiler spills registers.
bool TakesOwnSharedWord(Decoder::Opcode op) {
	return op == Decoder::Opcode::DS_WRITE_ADDTID_B32 || op == Decoder::Opcode::DS_READ_ADDTID_B32;
}

// Functions per program of a call group: 1 when only the called ones get a program
// (CallGroups::report), so that a new one leaves the others as they are.
size_t CallGroupSize(const CallGroups& groups) {
	return groups.report != nullptr ? 1u : 6u;
}

// Whether programs that hold some of a shader's functions each can stand for it: one call through a
// table, and nothing before it that another program must not repeat or whose result differs then.
// Memory writes before it are the first program's (WritesMemory).
bool CanSplitCalls(const ShaderSource& source) {
	if (source.calls.size() != 1 || !source.calls[0].table || source.calls[0].table->in_walk)
		return false;
	const auto call        = source.decoded.instructions[source.calls[0].instruction].pc;
	using Op               = Decoder::Opcode;
	const auto call_atomic = [](Op op) {
		return (op >= Op::BUFFER_ATOMIC_SWAP && op <= Op::BUFFER_ATOMIC_FMAX) ||
		       (op >= Op::IMAGE_ATOMIC_SWAP && op <= Op::IMAGE_ATOMIC_FMAX);
	};
	return std::ranges::none_of(source.decoded.instructions, [&](const auto& inst) {
		// Spilled registers are written and read again in each program.
		return (inst.family == Decoder::Family::DS && !TakesOwnSharedWord(inst.opcode)) ||
		       (inst.pc < call && call_atomic(inst.opcode));
	});
}

// Whether a function can run on its lanes alone (LaneGroup::apart): nothing it or the caller does
// reads other lanes.
bool RunsApart(std::span<const Decoder::Instruction> code) {
	using Op = Decoder::Opcode;
	return std::ranges::none_of(code, [](const Decoder::Instruction& inst) {
		return (inst.family == Decoder::Family::DS && !TakesOwnSharedWord(inst.opcode)) ||
		       inst.opcode == Op::V_READLANE_B32 || inst.opcode == Op::V_WRITELANE_B32 ||
		       inst.opcode == Op::V_PERMLANE16_B32 || inst.opcode == Op::V_PERMLANEX16_B32 ||
		       std::ranges::any_of(
		           std::array {&inst.dst, &inst.dst2, &inst.src0, &inst.src1, &inst.src2,
		                       &inst.src3},
		           [](const auto* operand) { return operand->dpp || operand->dpp8; });
	});
}

// Whether to link the functions a BVH walk calls on each triangle it tests (alpha tests, most
// say): when ray queries run the walk. A walk the shader runs itself takes drivers minutes to
// compile with them inlined, so there every triangle is a hit, as the walk assumes before the call.
bool HitTests(const CompileOptions& options) {
	return options.profile != nullptr && options.profile->ray_query;
}

// Whether the innermost loop around an instruction intersects BVH nodes.
bool InBvhLoop(const Decoder::Program& program, uint32_t index) {
	const auto pc   = program.instructions[index].pc;
	uint32_t   size = UINT32_MAX, first = 0, last = 0;
	for (const auto& inst: program.instructions) {
		if (!Decoder::IsDirectBranch(inst.opcode) || inst.branch_target > pc || inst.pc < pc)
			continue;
		if (inst.pc - inst.branch_target >= size) continue;
		size  = inst.pc - inst.branch_target;
		first = inst.branch_target;
		last  = inst.pc;
	}
	return size != UINT32_MAX && std::ranges::any_of(program.instructions, [&](const auto& inst) {
		       return inst.pc >= first && inst.pc <= last &&
		              (inst.opcode == Decoder::Opcode::IMAGE_BVH_INTERSECT_RAY ||
		               inst.opcode == Decoder::Opcode::IMAGE_BVH8_INTERSECT_RAY);
	       });
}

// A constant the value folds to, before constant propagation has run.
std::optional<uint32_t> Folded(IR::Value value, uint32_t depth = 0) {
	using namespace IR;
	value = value.Resolve();
	if (value.IsImmediate()) {
		return value.GetType() == Type::U32 ? std::optional {value.U32()} : std::nullopt;
	}
	const auto* inst = value.TryInstruction();
	if (inst == nullptr || depth > 8 || inst->NumArgs() != 2) return std::nullopt;
	const auto a = Folded(inst->Arg(0), depth + 1);
	const auto b = Folded(inst->Arg(1), depth + 1);
	if (!a || !b) return std::nullopt;
	switch (inst->GetOpcode()) {
		case ValueOpcode::BitwiseAnd32: return *a & *b;
		case ValueOpcode::BitwiseOr32: return *a | *b;
		case ValueOpcode::IAdd32: return *a + *b;
		case ValueOpcode::IMul32: return *a * *b;
		case ValueOpcode::ShiftLeftLogical32: return *a << (*b & 31u);
		default: return std::nullopt;
	}
}

// Low bits of a byte offset known to be zero: a table index scaled to its record size.
uint32_t KnownZeroLowBits(IR::Value value, uint32_t depth = 0) {
	using namespace IR;
	if (const auto constant = Folded(value)) {
		return *constant == 0 ? 32u : static_cast<uint32_t>(std::countr_zero(*constant));
	}
	const auto* inst = value.Resolve().TryInstruction();
	if (inst == nullptr || depth > 16) return 0;
	const auto arg = [&](size_t index) { return KnownZeroLowBits(inst->Arg(index), depth + 1); };
	switch (inst->GetOpcode()) {
		case ValueOpcode::ShiftLeftLogical32: {
			const auto shift = Folded(inst->Arg(1));
			return std::min(32u, arg(0) + (shift ? *shift & 31u : 0u));
		}
		case ValueOpcode::IMul32: return std::min(32u, arg(0) + arg(1));
		case ValueOpcode::IAdd32:
		case ValueOpcode::BitwiseOr32:
		case ValueOpcode::BitwiseXor32: return std::min(arg(0), arg(1));
		case ValueOpcode::BitwiseAnd32: return std::max(arg(0), arg(1));
		default: return 0;
	}
}

// Splits a byte offset into a part the SRT gives and the factors the GPU-computed rest is made of.
struct TableOffset {
	IR::U32              start;
	std::vector<IR::U32> steps;
};

TableOffset SplitTableOffset(IR::Program& query, IR::IREmitter& ir, IR::Value value,
                             uint32_t depth = 0) {
	using namespace IR;
	value = value.Resolve();
	if (ValidateRuntimeValue(query, value, RuntimeValueType::Integer)) return {U32(value), {}};
	const auto* inst  = value.TryInstruction();
	const auto  whole = [&] {
		return TableOffset {U32(Value(0u)),
		                    {U32(Value(1u << std::min(KnownZeroLowBits(value), 31u)))}};
	};
	if (inst == nullptr || depth > 16) return whole();
	const auto op = inst->GetOpcode();
	// One lane's value (a loop that takes the lanes with one record at a time) splits as every
	// lane's.
	if (op == ValueOpcode::ReadFirstLane) {
		return SplitTableOffset(query, ir, inst->Arg(0), depth + 1);
	}
	if (inst->NumArgs() != 2) return whole();
	const std::array args {inst->Arg(0), inst->Arg(1)};
	if (op == ValueOpcode::IAdd32) {
		auto       sum   = SplitTableOffset(query, ir, args[0], depth + 1);
		const auto other = SplitTableOffset(query, ir, args[1], depth + 1);
		sum.start        = ir.IAdd(sum.start, other.start);
		sum.steps.insert(sum.steps.end(), other.steps.begin(), other.steps.end());
		return sum;
	}
	const bool shift = op == ValueOpcode::ShiftLeftLogical32;
	if (!shift && op != ValueOpcode::IMul32) return whole();
	for (uint32_t side = shift ? 1u : 0u; side < 2u; ++side) {
		const auto factor = args[side].Resolve();
		if (!ValidateRuntimeValue(query, factor, RuntimeValueType::Integer)) continue;
		auto       scaled = SplitTableOffset(query, ir, args[1u - side], depth + 1);
		const auto scale  = [&](U32 term) {
			return shift ? ir.ShiftLeftLogical(term, U32(factor)) : ir.IMul(term, U32(factor));
		};
		scaled.start = scale(scaled.start);
		for (auto& step: scaled.steps)
			step = scale(step);
		return scaled;
	}
	return whole();
}

// Both target words read by one scalar buffer load at a GPU-computed offset from a buffer whose V#
// the SRT holds: a table of function records.
std::optional<ShaderSource::CallTable> FindCallTable(IR::Program&             query,
                                                     std::array<IR::Value, 2> words) {
	using namespace IR;
	auto* low  = words[0].Resolve().TryInstruction();
	auto* high = words[1].Resolve().TryInstruction();
	if (low == nullptr || high == nullptr || low->GetOpcode() != ValueOpcode::ReadConstBuffer ||
	    high->GetOpcode() != ValueOpcode::ReadConstBuffer || !(low->Arg(0) == high->Arg(0)) ||
	    !(low->Arg(1) == high->Arg(1))) {
		return std::nullopt;
	}
	const auto low_info  = query.memory_info.at(low->Flags<MemoryFlags>().index);
	const auto high_info = query.memory_info.at(high->Flags<MemoryFlags>().index);
	if (high_info.offset != low_info.offset + 4u) return std::nullopt;
	auto* resource = low->Arg(0).Resolve().TryInstruction();
	if (resource == nullptr || resource->GetOpcode() != ValueOpcode::GetBufferResource) {
		return std::nullopt;
	}
	ShaderSource::CallTable table;
	for (uint32_t dword = 0; dword < 4u; ++dword) {
		const auto value = resource->Arg(dword).Resolve();
		if (!ValidateRuntimeValue(query, value, RuntimeValueType::Integer)) return std::nullopt;
		auto& root = query.value_storage.emplace_back(ValueOpcode::ReferenceU32);
		root.SetArg(0, value);
		table.descriptor[dword] = Value(&root);
	}
	table.field        = low_info.offset;
	const auto bits    = KnownZeroLowBits(low->Arg(1));
	table.record_bytes = bits >= 3u ? 1u << std::min(bits, 16u) : 0u;
	IREmitter  ir(query.blocks.front());
	const auto split = SplitTableOffset(query, ir, low->Arg(1));
	const auto keep  = [&](U32 value) {
		auto& root = query.value_storage.emplace_back(ValueOpcode::ReferenceU32);
		root.SetArg(0, value);
		return Value(&root);
	};
	table.start = keep(split.start);
	for (const auto& step: split.steps)
		table.steps.push_back(keep(step));
	return table;
}

// Whether an instruction may write `reg`: a memory instruction's data registers count, stores too.
bool WritesVectorRegister(const Decoder::Instruction& inst, uint32_t reg) {
	if (inst.dst.kind != Decoder::OperandKind::Vgpr) return false;
	uint32_t size = std::max(inst.data_dwords, 1u);
	switch (inst.opcode) {
		case Decoder::Opcode::V_ADD_F64:
		case Decoder::Opcode::V_ASHRREV_I64:
		case Decoder::Opcode::V_CEIL_F64:
		case Decoder::Opcode::V_CVT_F64_F32:
		case Decoder::Opcode::V_CVT_F64_I32:
		case Decoder::Opcode::V_CVT_F64_U32:
		case Decoder::Opcode::V_FLOOR_F64:
		case Decoder::Opcode::V_FMA_F64:
		case Decoder::Opcode::V_FRACT_F64:
		case Decoder::Opcode::V_LSHLREV_B64:
		case Decoder::Opcode::V_LSHRREV_B64:
		case Decoder::Opcode::V_MAD_U64_U32:
		case Decoder::Opcode::V_MAX_F64:
		case Decoder::Opcode::V_MIN_F64:
		case Decoder::Opcode::V_MUL_F64:
		case Decoder::Opcode::V_RCP_F64:
		case Decoder::Opcode::V_TRUNC_F64: size = std::max(size, 2u); break;
		default: break;
	}
	return reg >= inst.dst.reg && reg < inst.dst.reg + size;
}

// The one V_WRITELANE_B32 of an SGPR that gives what the V_READLANE_B32 at `index` reads: no other
// instruction writes that lane of the VGPR.
std::optional<uint32_t> SpilledLaneWrite(const Decoder::Program& program, uint32_t index) {
	const auto& read     = program.instructions[index];
	const auto  constant = [](const Decoder::Operand& operand) {
		return operand.kind == Decoder::OperandKind::LiteralConstant ||
		       operand.kind == Decoder::OperandKind::IntegerInlineConstant;
	};
	if (read.opcode != Decoder::Opcode::V_READLANE_B32 ||
	    read.src0.kind != Decoder::OperandKind::Vgpr || !constant(read.src1)) {
		return std::nullopt;
	}
	std::optional<uint32_t> write;
	for (uint32_t i = 0; i < program.instructions.size(); ++i) {
		const auto& inst = program.instructions[i];
		if (inst.opcode == Decoder::Opcode::V_MOVRELD_B32) return std::nullopt;
		if (inst.opcode != Decoder::Opcode::V_WRITELANE_B32) {
			if (WritesVectorRegister(inst, read.src0.reg)) return std::nullopt;
			continue;
		}
		if (inst.dst.reg != read.src0.reg) continue;
		if (!constant(inst.src1)) return std::nullopt;
		if (inst.src1.value != read.src1.value) continue;
		if (write || inst.src0.kind != Decoder::OperandKind::Sgpr) return std::nullopt;
		write = i;
	}
	return write;
}

// The one instruction that gives a VGPR what the lanes that run `before` read from it, if every
// path from it only takes lanes out of EXEC or restores an EXEC saved since: the lanes that run
// then ran it too. Calls are taken to keep the register, as the caller reads it after them; they
// are added to `crossed_calls`.
std::optional<uint32_t> FindVectorDefinition(const Decoder::Program& program,
                                             const CFG::Graph& graph, uint32_t before, uint32_t reg,
                                             uint32_t               wave_size,
                                             std::vector<uint32_t>& crossed_calls) {
	const auto within = std::ranges::find_if(graph.blocks, [before](const auto& block) {
		return block.inst_begin <= before && before < block.inst_end;
	});
	if (within == graph.blocks.end()) return std::nullopt;
	std::vector<std::pair<uint32_t, uint32_t>> pending {{within->id, before}};
	std::set<std::pair<uint32_t, uint32_t>>    visited;
	std::set<uint32_t>      passed; // Instructions on the paths from the definition.
	std::optional<uint32_t> definition;
	while (!pending.empty()) {
		const auto [id, end] = pending.back();
		pending.pop_back();
		if (!visited.emplace(id, end).second) continue;
		const auto* block = graph.FindBlock(id);
		bool        found = false;
		for (uint32_t i = end; !found && i > block->inst_begin;) {
			found = WritesVectorRegister(program.instructions[--i], reg);
			if (!found) {
				passed.insert(i);
			} else if (definition && *definition != i) {
				return std::nullopt;
			} else {
				definition = i;
			}
		}
		if (found) continue;
		if (id == graph.entry_block || block->predecessors.empty()) return std::nullopt;
		for (const auto predecessor: block->predecessors) {
			pending.emplace_back(predecessor, graph.blocks[predecessor].inst_end);
		}
	}
	if (!definition) return std::nullopt;
	constexpr uint32_t ExecLo = 126u, ExecHi = 127u;
	for (const auto i: passed) {
		const auto& inst = program.instructions[i];
		if (inst.opcode == Decoder::Opcode::S_SWAPPC_B64) {
			crossed_calls.push_back(i);
			continue;
		}
		// A comparison leaves out the lanes that do not run it.
		if (inst.family == Decoder::Family::VOPC || inst.family == Decoder::Family::VOP3 ||
		    inst.opcode == Decoder::Opcode::S_AND_SAVEEXEC_B32 ||
		    inst.opcode == Decoder::Opcode::S_AND_SAVEEXEC_B64 ||
		    (!CFG::MayWriteScalarRegister(inst, ExecLo, wave_size) &&
		     !CFG::MayWriteScalarRegister(inst, ExecHi, wave_size))) {
			continue;
		}
		const auto moves = [](const Decoder::Instruction& move) {
			return move.opcode == Decoder::Opcode::S_MOV_B32 ||
			       move.opcode == Decoder::Opcode::S_MOV_B64;
		};
		if (!moves(inst) || inst.src0.kind != Decoder::OperandKind::Sgpr) {
			return std::nullopt;
		}
		const auto save =
		    CFG::FindScalarDefinition(program, graph, i, inst.src0.reg, wave_size, crossed_calls);
		if (!save || *save == UINT32_MAX || !passed.contains(*save) ||
		    program.instructions[*save].opcode != inst.opcode ||
		    program.instructions[*save].src0.kind != Decoder::OperandKind::ExecLo) {
			return std::nullopt;
		}
	}
	return definition;
}

} // namespace

void PrepareCallTargets(ShaderSource& source, const CompileOptions& options) {
	using namespace IR;
	EXIT_NOT_IMPLEMENTED(options.stage != ShaderType::Compute);
	source.wave_size = options.wave_size;
	for (uint32_t i = 0; i < source.decoded.instructions.size(); ++i) {
		if (source.decoded.instructions[i].opcode != Decoder::Opcode::S_SWAPPC_B64) continue;
		source.calls.push_back({.instruction = i});
	}
	const auto graph = CFG::BuildGraph(source.decoded);
	Program query;
	query.stage = options.stage;
	query.user_data_base = options.user_data_base;
	query.user_data_count = static_cast<uint32_t>(options.user_data.size());
	query.wave_size = options.wave_size;
	auto& block = *query.block_storage.emplace_back(std::make_unique<Block>());
	query.blocks.push_back(&block);
	struct Producer { bool ready = false; std::map<uint32_t, Value> values; };
	std::map<uint32_t, Producer> producers;
	std::function<Value(uint32_t, uint32_t)> Register, VectorRegister;
	std::function<Value(uint32_t, Value)> Resolve = [&](uint32_t before, Value value) -> Value {
		value = value.Resolve();
		auto* inst = value.TryInstruction();
		if (inst == nullptr) return value;
		uint32_t code = UINT32_MAX;
		switch (inst->GetOpcode()) {
			case ValueOpcode::GetScalarRegister: code = static_cast<uint32_t>(inst->Arg(0).ScalarRegister()); break;
			case ValueOpcode::GetVccLo: code = 106u; break;
			case ValueOpcode::GetVccHi: code = 107u; break;
			case ValueOpcode::GetVectorRegister: {
				const auto result =
				    VectorRegister(before, static_cast<uint32_t>(inst->Arg(0).VectorRegister()));
				inst->ReplaceUsesWith(result);
				return result;
			}
			default: break;
		}
		if (code != UINT32_MAX) {
			const auto result = Register(before, code);
			inst->ReplaceUsesWith(result);
			return result;
		}
		for (size_t i = 0; i < inst->NumArgs(); ++i) inst->SetArg(i, Resolve(before, inst->Arg(i)));
		return value;
	};
	Register = [&](uint32_t before, uint32_t code) -> Value {
		std::vector<uint32_t> crossed_calls;
		const auto definition = CFG::FindScalarDefinition(source.decoded, graph, before, code,
		                                                  source.wave_size, crossed_calls);
		// Several reaching definitions select the value on the GPU, so no SRT walk evaluates it.
		if (!definition) return Value(&block.AppendNewInst(ValueOpcode::UndefU32));
		const auto index = *definition;
		for (const auto crossed: crossed_calls) {
			std::ranges::find(source.calls, crossed, &ShaderSource::Call::instruction)->preserved_registers.set(code);
		}
		if (index == UINT32_MAX) {
			EXIT_IF(code < query.user_data_base || code - query.user_data_base >= query.user_data_count);
			return IREmitter(&block).GetUserData(static_cast<ScalarReg>(code));
		}
		auto [entry, inserted] = producers.try_emplace(index);
		auto& producer = entry->second;
		if (const auto save = inserted ? SpilledLaneWrite(source.decoded, index) : std::nullopt) {
			// A scalar register restored from the VGPR lane that saved it.
			const auto& saved = source.decoded.instructions[*save].src0;
			producer.values.emplace(code, Register(*save, saved.reg));
			producer.ready = true;
		} else if (inserted) {
			Block translated;
			Frontend::Translator translator(query, &translated, 1u, Frontend::NoLaneSpills,
			    options.input_info.compute->float_mode);
			translator.TranslateInstruction(source.decoded.instructions[index]);
			for (const auto& inst: translated) {
				uint32_t destination = UINT32_MAX;
				Value value;
				switch (inst.GetOpcode()) {
					case ValueOpcode::SetScalarRegister:
						destination = static_cast<uint32_t>(inst.Arg(0).ScalarRegister()); value = inst.Arg(1); break;
					case ValueOpcode::SetVccLo: destination = 106u; value = inst.Arg(0); break;
					case ValueOpcode::SetVccHi: destination = 107u; value = inst.Arg(0); break;
					default: break;
				}
				if (destination != UINT32_MAX) producer.values.insert_or_assign(destination, value);
			}
			for (auto& [destination, value]: producer.values) value = Resolve(index, value);
			for (auto& inst: translated) inst.SetParent(&block);
			block.Instructions().splice(block.end(), translated.Instructions());
			producer.ready = true;
		}
		// A lane saved again from its own restored value: no SRT walk evaluates it.
		if (!producer.ready) return Value(&block.AppendNewInst(ValueOpcode::UndefU32));
		EXIT_IF(!producer.values.contains(code));
		return producer.values.at(code).Resolve();
	};
	// What the lanes that run an instruction read from a VGPR, through one ALU instruction at a
	// time.
	std::map<uint32_t, Value> vectors;
	VectorRegister = [&](uint32_t before, uint32_t reg) -> Value {
		const auto undefined = [&] { return Value(&block.AppendNewInst(ValueOpcode::UndefU32)); };
		std::vector<uint32_t> crossed_calls;
		const auto            definition = FindVectorDefinition(source.decoded, graph, before, reg,
		                                                        source.wave_size, crossed_calls);
		if (!definition) return undefined();
		const auto& inst = source.decoded.instructions[*definition];
		if ((inst.family != Decoder::Family::VOP1 && inst.family != Decoder::Family::VOP2 &&
		     inst.family != Decoder::Family::VOP3) ||
		    inst.dst.reg != reg || inst.data_dwords > 1u) {
			return undefined();
		}
		// The scalar registers it reads must have a definition too: not every one a lane has does.
		for (const auto* operand: {&inst.src0, &inst.src1, &inst.src2}) {
			uint32_t code = 0;
			if (operand->kind == Decoder::OperandKind::Sgpr)
				code = operand->reg;
			else if (operand->kind == Decoder::OperandKind::VccLo)
				code = 106u;
			else if (operand->kind == Decoder::OperandKind::VccHi)
				code = 107u;
			else
				continue;
			std::vector<uint32_t> calls;
			const auto scalar = CFG::FindScalarDefinition(source.decoded, graph, *definition, code,
			                                              source.wave_size, calls);
			if (scalar == UINT32_MAX && (code < query.user_data_base ||
			                             code - query.user_data_base >= query.user_data_count)) {
				return undefined();
			}
		}
		for (const auto crossed: crossed_calls) {
			std::ranges::find(source.calls, crossed, &ShaderSource::Call::instruction)
			    ->preserved_vectors.set(reg);
		}
		auto [entry, inserted] = vectors.try_emplace(*definition);
		if (!inserted) return entry->second.IsEmpty() ? undefined() : entry->second.Resolve();
		Block                translated;
		Frontend::Translator translator(query, &translated, 1u, Frontend::NoLaneSpills,
		                                options.input_info.compute->float_mode);
		translator.TranslateInstruction(inst);
		Value value;
		for (const auto& written: translated) {
			if (written.GetOpcode() == ValueOpcode::SetVectorRegister &&
			    static_cast<uint32_t>(written.Arg(0).VectorRegister()) == reg)
				value = written.Arg(1);
		}
		// The lanes that read it all ran it.
		const auto* select = value.IsEmpty() ? nullptr : value.Resolve().TryInstruction();
		if (select != nullptr && select->GetOpcode() == ValueOpcode::SelectU32 &&
		    select->Arg(0).Resolve().TryInstruction() != nullptr &&
		    select->Arg(0).Resolve().Instruction()->GetOpcode() == ValueOpcode::GetExec) {
			value = select->Arg(1);
		}
		if (!value.IsEmpty()) value = Resolve(*definition, value);
		for (auto& moved: translated)
			moved.SetParent(&block);
		block.Instructions().splice(block.end(), translated.Instructions());
		vectors[*definition] = value;
		return value.IsEmpty() ? undefined() : value.Resolve();
	};
	for (auto& site: source.calls) {
		const auto& call = source.decoded.instructions[site.instruction];
		EXIT_NOT_IMPLEMENTED(call.src0.kind != Decoder::OperandKind::Sgpr ||
		                     call.dst.kind != Decoder::OperandKind::Sgpr ||
		                     call.src0.reg != call.dst.reg || call.dst.reg >= 105u);
		std::array<Value, 2> words;
		bool                 scalar = true;
		for (uint32_t i = 0; i < 2u; ++i) {
			words[i] = Register(site.instruction, call.src0.reg + i);
			scalar   = scalar && ValidateRuntimeValue(query, words[i], RuntimeValueType::Integer);
		}
		if (!scalar) {
			// The GPU selects the target: supported when it comes from a table of records.
			if (auto table = FindCallTable(query, words)) {
				site.table           = std::move(table);
				site.table->in_walk  = InBvhLoop(source.decoded, site.instruction);
				site.table->hit_test = site.table->in_walk && !HitTests(options);
				continue;
			}
			for (const auto& value: words) {
				EXIT_IF(!ValidateRuntimeValue(query, value, RuntimeValueType::Integer) &&
				        value.Instruction()->GetOpcode() != ValueOpcode::ReadConstBuffer);
			}
			source.unsupported_call_pc = call.pc;
			source.calls.clear();
			return;
		}
		for (uint32_t i = 0; i < 2u; ++i) {
			auto& root = query.value_storage.emplace_back(ValueOpcode::ReferenceU32);
			root.SetArg(0, words[i]);
			site.target[i] = Value(&root);
		}
	}
	RewriteToSsa(query.blocks);
	ConstantPropagationPass(query.blocks, query.wave_size);
	RemoveIdentities(query);
	EliminateDeadCode(query.blocks);
	for (auto& site: source.calls) {
		const auto roots =
		    site.table ? std::span<Value>(site.table->descriptor) : std::span<Value>(site.target);
		for (auto& value: roots)
			value = value.Instruction()->Arg(0).Resolve();
		if (!site.table) continue;
		site.table->start = site.table->start.Instruction()->Arg(0).Resolve();
		for (auto& step: site.table->steps)
			step = step.Instruction()->Arg(0).Resolve();
	}
	query.value_storage.clear();
	for (auto& inst: block) {
		inst.SetParent(nullptr);
		if (inst.GetOpcode() == ValueOpcode::LoadAddressU32 || inst.GetOpcode() == ValueOpcode::ReadConstBuffer)
			inst.SetFlags(MemoryFlags {.index = inst.Flags<MemoryFlags>().index});
	}
	query.value_storage.splice(query.value_storage.end(), block.Instructions());
	source.call_targets = std::move(static_cast<ResourcePlan&>(query));
	std::vector<Value> targets;
	for (const auto& site: source.calls) {
		if (site.table) {
			targets.insert(targets.end(), site.table->descriptor.begin(),
			               site.table->descriptor.end());
			targets.push_back(site.table->start);
			targets.insert(targets.end(), site.table->steps.begin(), site.table->steps.end());
		} else {
			targets.insert(targets.end(), site.target.begin(), site.target.end());
		}
	}
	CompileSrtWalker(source.call_targets, targets);
	source.group = options.input_info.compute->call_group;
	if (CanSplitCalls(source)) source.groups = std::make_shared<CallGroups>();
}

namespace {

// SOPC S_CMP_EQ_U32 literal, s<reg>; SOPP S_CBRANCH_SCC0 and S_BRANCH.
constexpr uint32_t CompareEqualLiteral(uint32_t reg) {
	return 0xbf000000u | 6u << 16u | reg << 8u | 255u;
}
constexpr uint32_t BranchIfSccZero  = 0xbf840000u;
constexpr uint32_t Branch           = 0xbf820000u;
constexpr uint32_t BranchIfExecZero = 0xbf880000u;

// The record values a table names now: nonzero addresses that fit the guest address space.
std::vector<uint64_t> TableFunctions(ShaderSource::CallTable&       table,
                                     const std::array<uint32_t, 4>& descriptor, uint32_t start,
                                     uint32_t step, const IR::SrtRuntime& runtime,
                                     uint32_t& records) {
	records                = 0;
	const uint64_t base    = descriptor[0] | uint64_t {descriptor[1] & 0xffffu} << 32u;
	const uint32_t stride  = (descriptor[1] >> 16u) & 0x3fffu;
	const bool     stepped = step >= 8u && step % 4u == 0u && start % 4u == 0u;
	// The offset has 32 bits, so a step past half of them walks the table backwards. No other
	// index is taken to wrap: the words between two records are not functions.
	const uint32_t apart   = std::min(step, 0u - step);
	const uint32_t spacing = stepped                   ? apart
	                         : table.record_bytes != 0 ? table.record_bytes
	                                                   : stride;
	const uint32_t first   = table.field + (stepped ? start % apart : 0u);
	const uint64_t bytes   = std::min(
	    stride != 0 ? uint64_t {descriptor[2]} * stride : uint64_t {descriptor[2]}, MaxTableBytes);
	if (base == 0 || spacing < 8u || spacing % 4u != 0 || table.field % 4u != 0 ||
	    bytes < first + 8ull || runtime.read_specialization_memory == nullptr) {
		return {};
	}
	std::vector<uint32_t> words(bytes / 4u);
	if (!runtime.read_specialization_memory(runtime.userdata, base, words)) return {};
	table.base  = base;
	table.bytes = words.size() * sizeof(uint32_t);
	std::vector<uint64_t> functions;
	for (uint64_t at = first; at + 8u <= bytes; at += spacing) {
		++records;
		const uint64_t value = words[at / 4u] | uint64_t {words[at / 4u + 1u]} << 32u;
		if ((value & ~uint64_t {3}) != 0 && (value >> 48u) == 0) functions.push_back(value);
	}
	std::ranges::sort(functions);
	functions.erase(std::ranges::unique(functions).begin(), functions.end());
	return functions;
}

// Why the leaf `function` cannot replace `call`, or null when it can.
const char* LeafProblem(const std::vector<Decoder::Instruction>& function,
                        const Decoder::Program& caller, const Decoder::Instruction& call,
                        const ShaderSource::Call& site, uint32_t wave_size) {
	// VGPRs whose lanes hold registers the caller saved before the call and restores after it.
	std::map<uint32_t, uint32_t> saves;
	if (site.table) {
		for (const auto& inst: caller.instructions) {
			if (inst.opcode == Decoder::Opcode::V_WRITELANE_B32 && inst.pc < call.pc) {
				saves[inst.dst.reg] |= 1u;
			} else if (inst.opcode == Decoder::Opcode::V_READLANE_B32 && inst.pc > call.pc &&
			           inst.src0.kind == Decoder::OperandKind::Vgpr) {
				saves[inst.src0.reg] |= 2u;
			}
		}
	}
	const uint32_t size = function.back().pc + function.back().word_count * sizeof(uint32_t);
	for (const auto& inst: function) {
		for (uint32_t reg = 0; site.preserved_vectors.any() && reg < site.preserved_vectors.size();
		     ++reg) {
			if (site.preserved_vectors[reg] && WritesVectorRegister(inst, reg))
				return "it overwrites a VGPR the target depends on";
		}
		const bool vector_alu =
		    inst.family == Decoder::Family::VOP1 || inst.family == Decoder::Family::VOP2 ||
		    inst.family == Decoder::Family::VOP3 || inst.family == Decoder::Family::VOP3P;
		if (vector_alu && inst.dst.kind == Decoder::OperandKind::Vgpr) {
			const auto saved = saves.find(inst.dst.reg);
			if (saved != saves.end() && saved->second == 3u)
				return "it overwrites a VGPR the caller saves registers in";
		}
		if (CFG::MayWriteScalarRegister(inst, call.dst.reg, wave_size) ||
		    CFG::MayWriteScalarRegister(inst, call.dst.reg + 1u, wave_size)) {
			return "it writes the return address";
		}
		for (uint32_t code = 0; code < site.preserved_registers.size(); ++code) {
			if (site.preserved_registers[code] &&
			    CFG::MayWriteScalarRegister(inst, code, wave_size))
				return "it clobbers a register the target depends on";
		}
		if (inst.opcode == Decoder::Opcode::S_SETPC_B64 &&
		    (inst.src0.kind != Decoder::OperandKind::Sgpr || inst.src0.reg != call.dst.reg)) {
			return "it returns through another register";
		}
		if (Decoder::IsDirectBranch(inst.opcode) && inst.branch_target >= size) {
			return "it branches outside itself";
		}
	}
	return nullptr;
}

} // namespace

const Decoder::Program& RefreshShaderSource(ShaderSource& source, const IR::SrtRuntime& runtime) {
	EXIT_IF(source.unsupported_call_pc != UINT32_MAX);
	auto& reads = source.reads;
	reads.clear();
	std::vector<uint32_t> flat;
	const bool walked = IR::WalkSrt(source.call_targets, runtime, flat, &reads);
	const auto read_code = [&](uint64_t address, std::span<uint32_t> words) {
		if (runtime.read_specialization_memory == nullptr ||
		    !runtime.read_specialization_memory(runtime.userdata, address, words)) return false;
		reads.emplace_back(address, words.size_bytes());
		return true;
	};
	// What each table names now; a name not linked or rejected yet links again.
	std::vector<std::vector<uint64_t>> named(source.calls.size());
	bool                               grown = false;
	for (size_t i = 0; i < source.calls.size(); ++i) {
		auto& site = source.calls[i];
		if (site.table) {
			auto& table = *site.table;
			if (table.hit_test) continue;
			std::array<uint32_t, 4> descriptor {};
			bool                    known = walked;
			for (uint32_t dword = 0; known && dword < 4u; ++dword) {
				known = IR::WalkedValue(source.call_targets, table.descriptor[dword],
				                        descriptor[dword]);
			}
			uint32_t start = 0, step = 0;
			known = known && IR::WalkedValue(source.call_targets, table.start, start);
			for (const auto& value: table.steps) {
				uint32_t factor = 0;
				known           = known && IR::WalkedValue(source.call_targets, value, factor);
				step            = std::gcd(step, factor);
			}
			if (known)
				named[i] = TableFunctions(table, descriptor, start, step, runtime, table.records);
			const auto linked_or_rejected = [&](uint64_t value) {
				return std::ranges::binary_search(table.functions, value) ||
				       std::ranges::find(table.rejected, value) != table.rejected.end();
			};
			if (source.groups) {
				// The table's functions this program holds.
				auto&       all    = source.groups->functions;
				const auto* report = source.groups->report;
				const auto  called = [&](uint64_t value) {
					if (report == nullptr) return true;
					const auto low = static_cast<uint32_t>(value);
					return source.group == 0 &&
					       report[(low >> IR::CallReportShift) % IR::CallReportWords] == low;
				};
				const size_t first = report != nullptr ? 1u : 0u;
				source.named_groups.reset();
				source.named_groups.set(0);
				std::erase_if(named[i], [&](uint64_t value) {
					auto place = static_cast<size_t>(std::ranges::find(all, value) - all.begin());
					if (place == all.size()) {
						if (!called(value)) return true;
						all.push_back(value);
					}
					place = place / CallGroupSize(*source.groups) + first;
					if (place >= CallGroups::Max) return true;
					source.named_groups.set(place);
					return place != source.group;
				});
			}
			const bool full = table.functions.size() >= MaxTableFunctions;
			grown = grown || (!full && !std::ranges::all_of(named[i], linked_or_rejected));
			continue;
		}
		uint32_t low = 0, high = 0;
		if (!walked || !IR::WalkedValue(source.call_targets, site.target[0], low) ||
		    !IR::WalkedValue(source.call_targets, site.target[1], high))
			EXIT("shader call at pc 0x%08x has an unavailable scalar target",
			     source.decoded.instructions[site.instruction].pc);
		// SWAPPC reads the old aliased pair and ignores the target's low two bits.
		const auto address = ((uint64_t {high} << 32u) | low) & ~uint64_t {3};
		EXIT_IF(address == 0u);
		site.address = address;
	}
	const auto query_reads = reads.size();
	if (source.linked && !grown) {
		// Every linked function still holds the code it was linked with.
		auto& linked = *source.linked;
		bool unchanged = true;
		// A scalar target still holds the code linked for it, wherever it moved.
		const auto code_of = [&](size_t call) {
			const auto& function = linked.functions[linked.call_functions[call]];
			return std::span(linked.code).subspan(function.offset, function.size);
		};
		for (size_t i = 0; unchanged && i < source.calls.size(); ++i) {
			if (source.calls[i].table) continue;
			const auto expected = code_of(i);
			bool       compared = false;
			for (size_t j = 0; j < i && !compared; ++j) {
				if (source.calls[j].table || source.calls[j].address != source.calls[i].address)
					continue;
				unchanged = std::ranges::equal(expected, code_of(j));
				compared  = true;
			}
			if (compared) continue;
			linked.observed_function.resize(expected.size());
			unchanged = read_code(source.calls[i].address, linked.observed_function) &&
			            std::ranges::equal(expected, linked.observed_function);
		}
		// Table functions are only read when linked.
		std::map<uint64_t, bool> recorded;
		for (const auto& function: linked.functions) {
			if (unchanged && function.table && recorded.emplace(function.address, true).second)
				reads.emplace_back(function.address, function.size * sizeof(uint32_t));
		}
		if (unchanged) return linked.decoded;
		reads.resize(query_reads);
	}
	ShaderSource::Linked linked {.code = source.code, .decoded = source.decoded};
	const auto& last = source.decoded.instructions.back();
	EXIT_NOT_IMPLEMENTED(last.opcode != Decoder::Opcode::S_ENDPGM);
	// Keep the caller's data/footer at native offsets. Expand leaf CFGs per call site
	// before SSA, so return edges neither require a dispatcher nor merge resource roots.
	uint32_t   function_pc = last.pc + last.word_count * sizeof(uint32_t);
	const auto call_end    = function_pc;
	// The leaf at an address, read once; null when a table names something else (`soft`).
	std::map<uint64_t, std::optional<std::vector<Decoder::Instruction>>> functions;
	std::map<uint64_t, const char*>                                      problems;
	const auto read_leaf = [&](uint64_t address, const Decoder::Instruction& call,
	                           bool soft) -> const std::vector<Decoder::Instruction>* {
		auto [entry, inserted] = functions.try_emplace(address);
		if (!inserted) return entry->second ? &*entry->second : nullptr;
		std::vector<Decoder::Instruction> function;
		const auto                        reject = [&](const char* reason) {
			problems[address] = reason;
			return nullptr;
		};
		// Guest memory is read a stretch of code at a time where it is mapped that far.
		std::vector<uint32_t> ahead;
		uint64_t              ahead_at = 0;
		const auto            fetch    = [&](uint64_t at, std::span<uint32_t> words) {
			if (at < ahead_at ||
			    at + words.size_bytes() > ahead_at + ahead.size() * sizeof(uint32_t)) {
				ahead.resize(1024);
				ahead_at = at;
				if (runtime.read_specialization_memory == nullptr ||
				    !runtime.read_specialization_memory(runtime.userdata, at, ahead)) {
					ahead.clear();
					return read_code(at, words);
				}
			}
			std::copy_n(ahead.begin() + (at - ahead_at) / sizeof(uint32_t), words.size(),
			            words.begin());
			return true;
		};
		for (uint32_t index = 0;;) {
			std::array<uint32_t, Decoder::MaxInstructionRawWords> words {};
			EXIT_IF(index > UINT32_MAX / sizeof(uint32_t) - words.size() ||
			        address > UINT64_MAX - (uint64_t {index} + words.size()) * sizeof(uint32_t));
			if (soft && index >= MaxFunctionWords) return reject("no return within its size limit");
			uint32_t             count = 1;
			Decoder::Instruction inst;
			for (;;) {
				if (!fetch(address + uint64_t {index} * sizeof(uint32_t),
				           std::span(words).first(count))) {
					if (soft) return reject("its code is not readable");
					EXIT("shader call at pc 0x%08x cannot read leaf code", call.pc);
				}
				inst = {};
				Decoder::DecodeInstruction(words, 0u, inst);
				if (inst.word_count <= count) break;
				count = inst.word_count;
			}
			inst.pc = index * sizeof(uint32_t);
			if (Decoder::IsDirectBranch(inst.opcode)) inst.branch_target += inst.pc;
			index += inst.word_count;
			const bool unsupported = inst.opcode == Decoder::Opcode::S_SWAPPC_B64 ||
			                         inst.opcode == Decoder::Opcode::S_GETPC_B64 ||
			                         inst.opcode == Decoder::Opcode::S_ENDPGM ||
			                         inst.opcode == Decoder::Opcode::UNKNOWN;
			if (soft && unsupported) return reject("it calls, reads its PC or ends the program");
			EXIT_NOT_IMPLEMENTED(unsupported);
			function.push_back(inst);
			if (inst.opcode == Decoder::Opcode::S_SETPC_B64) break;
		}
		entry->second = std::move(function);
		return &*entry->second;
	};
	// Appends a copy of `function` that returns to `return_pc`; returns where it starts.
	const auto link = [&](const std::vector<Decoder::Instruction>& function, uint64_t address,
	                      uint32_t return_pc, bool table) {
		const uint32_t function_size = function.back().pc + function.back().word_count * sizeof(uint32_t);
		EXIT_IF(function_pc > UINT32_MAX - function_size);
		const auto function_offset = static_cast<uint32_t>(linked.code.size());
		const auto start           = function_pc;
		for (auto inst: function) {
			linked.code.insert(linked.code.end(), inst.raw, inst.raw + inst.word_count);
			if (inst.opcode == Decoder::Opcode::S_SETPC_B64) {
				inst.opcode = Decoder::Opcode::S_BRANCH;
				inst.branch_target = return_pc;
			} else if (Decoder::IsDirectBranch(inst.opcode)) {
				EXIT_IF(inst.branch_target >= function_size);
				inst.branch_target += function_pc;
			}
			inst.pc += function_pc;
			linked.decoded.instructions.push_back(std::move(inst));
		}
		linked.functions.push_back({function_offset, function_size / 4u, address, table});
		function_pc += function_size;
		return start;
	};
	// Appends one synthetic instruction.
	const auto emit = [&](std::initializer_list<uint32_t> words, uint32_t target = UINT32_MAX) {
		Decoder::Instruction                                  inst;
		std::array<uint32_t, Decoder::MaxInstructionRawWords> raw {};
		std::ranges::copy(words, raw.begin());
		Decoder::DecodeInstruction(raw, 0u, inst);
		EXIT_IF(inst.word_count != words.size());
		inst.pc = function_pc;
		if (target != UINT32_MAX) inst.branch_target = target;
		linked.code.insert(linked.code.end(), words);
		linked.decoded.instructions.push_back(inst);
		function_pc += inst.word_count * sizeof(uint32_t);
	};
	for (size_t i = 0; i < source.calls.size(); ++i) {
		auto&       site      = source.calls[i];
		const auto& call      = source.decoded.instructions[site.instruction];
		const auto  return_pc = call.pc + call.word_count * sizeof(uint32_t);
		linked.call_functions.push_back(static_cast<uint32_t>(linked.functions.size()));
		if (!site.table) {
			const auto* function = read_leaf(site.address, call, false);
			if (const auto* problem =
			        LeafProblem(*function, source.decoded, call, site, source.wave_size)) {
				EXIT("shader call at pc 0x%08x cannot inline its leaf: %s", call.pc, problem);
			}
			linked.decoded.instructions[site.instruction].branch_target =
			    link(*function, site.address, return_pc, false);
			continue;
		}
		// The call goes to a selector that compares the target with each function.
		auto& table = *site.table;
		for (const auto value: named[i]) {
			if (table.functions.size() >= MaxTableFunctions) break;
			const auto found = std::ranges::lower_bound(table.functions, value);
			if ((found == table.functions.end() || *found != value) &&
			    std::ranges::find(table.rejected, value) == table.rejected.end()) {
				table.functions.insert(found, value);
			}
		}
		// An if-else chain, in the order a compiler lays one out, so that each function's code is
		// on its own path: per function S_CMP_EQ_U32 high; S_CBRANCH_SCC0 next; S_CMP_EQ_U32 low;
		// S_CBRANCH_SCC0 next; then its copy, which returns. No match skips the call.
		bool apart = source.groups != nullptr && RunsApart(source.decoded.instructions);
		for (const auto value: table.functions) {
			const auto* function = apart ? read_leaf(value & ~uint64_t {3}, call, true) : nullptr;
			apart                = apart && (function == nullptr || RunsApart(*function));
		}
		const uint32_t selector = function_pc;
		const auto     reg      = call.dst.reg;
		for (const auto value: table.functions) {
			const auto  address  = value & ~uint64_t {3};
			const auto* function = read_leaf(address, call, true);
			const char* problem = function == nullptr ? problems[address]
			                                          : LeafProblem(*function, source.decoded, call,
			                                                        site, source.wave_size);
			if (problem != nullptr) {
				table.rejected.push_back(value);
				continue;
			}
			const uint32_t size =
			    function->back().pc + function->back().word_count * sizeof(uint32_t);
			const uint32_t next = function_pc + 24u + (apart ? 4u : 0u) + size;
			emit({CompareEqualLiteral(reg + 1u), static_cast<uint32_t>(value >> 32u)});
			emit({BranchIfSccZero}, next);
			emit({CompareEqualLiteral(reg), static_cast<uint32_t>(value)});
			emit({BranchIfSccZero}, next);
			if (apart) {
				linked.decoded.call_states.push_back(
				    {function_pc, static_cast<uint32_t>(i), true, Decoder::Program::Lanes::Enter});
				emit({BranchIfExecZero}, return_pc);
				for (uint32_t code = 0; code < linked.decoded.lane_group.written.size(); ++code) {
					if (std::ranges::any_of(*function, [&](const auto& inst) {
						    return CFG::MayWriteScalarRegister(inst, code, source.wave_size);
					    }))
						linked.decoded.lane_group.written.set(code);
				}
			}
			linked.decoded.call_states.push_back(
			    {function_pc, static_cast<uint32_t>(i), true,
			     source.groups ? Decoder::Program::Lanes::Take : Decoder::Program::Lanes::Keep});
			link(*function, address, return_pc, true);
			if (source.groups)
				linked.decoded.lane_group.functions.push_back(static_cast<uint32_t>(value));
			if (source.groups && source.groups->report != nullptr && source.group != 0) {
				linked.decoded.lane_group.mask |=
				    uint64_t {1} << (static_cast<uint32_t>(value) * IR::CallMaskHash >>
				                     IR::CallMaskShift);
			}
		}
		std::erase_if(table.functions, [&](uint64_t value) {
			return std::ranges::find(table.rejected, value) != table.rejected.end();
		});
		if (source.groups) {
			linked.decoded.call_states.push_back(
			    {function_pc, static_cast<uint32_t>(i), false, Decoder::Program::Lanes::Drop});
			linked.decoded.lane_group.enabled    = true;
			linked.decoded.lane_group.first      = source.group == 0;
			linked.decoded.lane_group.caller_end = call_end;
			linked.decoded.lane_group.apart      = apart;
			linked.decoded.lane_group.queued =
			    source.groups->report != nullptr &&
			    (source.group == 0 || (apart && table.functions.size() == 1u));
			if (source.groups->report != nullptr && source.group == 0)
				linked.decoded.lane_group.report = call.dst.reg;
			if (apart) {
				linked.decoded.call_states.push_back({static_cast<uint32_t>(return_pc),
				                                      static_cast<uint32_t>(i), true,
				                                      Decoder::Program::Lanes::Leave});
			}
		} else {
			linked.decoded.call_states.push_back({function_pc, static_cast<uint32_t>(i), true});
		}
		emit({Branch}, return_pc);
		// The call keeps its return edge (block order follows execution), but writes no return
		// address: the selector reads the target from its registers.
		auto& linked_call         = linked.decoded.instructions[site.instruction];
		linked_call.branch_target = selector;
		linked_call.dst.kind      = Decoder::OperandKind::Null;
		linked.decoded.call_states.push_back({call.pc, static_cast<uint32_t>(i), false});
	}
	reads.resize(query_reads);
	std::map<uint64_t, bool> recorded;
	for (const auto& function: linked.functions) {
		if (recorded.emplace(function.address, true).second)
			reads.emplace_back(function.address, function.size * sizeof(uint32_t));
	}
	linked.decoded.code = linked.code;
	std::ranges::stable_sort(linked.decoded.call_states, {}, &Decoder::Program::CallState::pc);
	linked.decoded.call_states.erase(std::ranges::unique(linked.decoded.call_states,
	                                                     [](const auto& a, const auto& b) {
		                                                     return a.pc == b.pc &&
		                                                            a.call == b.call &&
		                                                            a.restore == b.restore;
	                                                     })
	                                     .begin(),
	                                 linked.decoded.call_states.end());
	linked.observed_function.clear();
	for (const auto& function: linked.functions) {
		linked.observed_function.resize(
		    std::max<size_t>(linked.observed_function.size(), function.size));
	}

	source.linked = std::move(linked);
	++source.revision;
	return source.linked->decoded;
}

} // namespace Libs::Graphics::ShaderRecompiler

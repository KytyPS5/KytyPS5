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
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler {

namespace {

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
	if (inst == nullptr || depth > 16 || inst->NumArgs() != 2) return whole();
	const auto       op = inst->GetOpcode();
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
	std::function<Value(uint32_t, uint32_t)> Register;
	std::function<Value(uint32_t, Value)> Resolve = [&](uint32_t before, Value value) -> Value {
		value = value.Resolve();
		auto* inst = value.TryInstruction();
		if (inst == nullptr) return value;
		uint32_t code = UINT32_MAX;
		switch (inst->GetOpcode()) {
			case ValueOpcode::GetScalarRegister: code = static_cast<uint32_t>(inst->Arg(0).ScalarRegister()); break;
			case ValueOpcode::GetVccLo: code = 106u; break;
			case ValueOpcode::GetVccHi: code = 107u; break;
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
			// The GPU selects the target.
			if (FindCallTable(query, words)) {
				LOGF("shader call at pc 0x%08x selects its target from a table\n", call.pc);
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
	for (auto& site: source.calls)
		for (auto& value: site.target) value = value.Instruction()->Arg(0).Resolve();
	query.value_storage.clear();
	for (auto& inst: block) {
		inst.SetParent(nullptr);
		if (inst.GetOpcode() == ValueOpcode::LoadAddressU32 || inst.GetOpcode() == ValueOpcode::ReadConstBuffer)
			inst.SetFlags(MemoryFlags {.index = inst.Flags<MemoryFlags>().index});
	}
	query.value_storage.splice(query.value_storage.end(), block.Instructions());
	source.call_targets = std::move(static_cast<ResourcePlan&>(query));
	std::vector<Value> targets;
	for (const auto& site: source.calls) targets.insert(targets.end(), site.target.begin(), site.target.end());
	CompileSrtWalker(source.call_targets, targets);
}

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
	for (auto& site: source.calls) {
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
	if (source.linked) {
		auto& linked = *source.linked;
		bool unchanged = true;
		for (size_t i = 0; i < source.calls.size(); ++i) {
			const auto& function = linked.functions[i];
			const auto expected = std::span(linked.code).subspan(function.offset, function.size);
			const auto preceding = std::span(source.calls).first(i);
			const auto previous = std::ranges::find(preceding, source.calls[i].address, &ShaderSource::Call::address);
			if (previous != preceding.end()) {
				const auto& observed = linked.functions[previous - preceding.begin()];
				if (std::ranges::equal(expected, std::span(linked.code).subspan(observed.offset, observed.size))) continue;
				unchanged = false;
				break;
			}
			linked.observed_function.resize(function.size);
			if (!read_code(source.calls[i].address, linked.observed_function) ||
			    !std::ranges::equal(expected, linked.observed_function)) {
				unchanged = false;
				break;
			}
		}
		if (unchanged) return linked.decoded;
		reads.resize(query_reads);
	}
	ShaderSource::Linked linked {.code = source.code, .decoded = source.decoded};
	const auto& last = source.decoded.instructions.back();
	EXIT_NOT_IMPLEMENTED(last.opcode != Decoder::Opcode::S_ENDPGM);
	// Keep the caller's data/footer at native offsets. Expand leaf CFGs per call site
	// before SSA, so return edges neither require a dispatcher nor merge resource roots.
	uint32_t function_pc = last.pc + last.word_count * sizeof(uint32_t);
	std::map<uint64_t, std::vector<Decoder::Instruction>> functions;
	for (size_t i = 0; i < source.calls.size(); ++i) {
		const auto& site = source.calls[i];
		const auto& call = source.decoded.instructions[site.instruction];
		const auto address = source.calls[i].address;
		auto [entry, inserted] = functions.try_emplace(address);
		auto& function = entry->second;
		if (inserted) {
			for (uint32_t index = 0;;) {
				std::array<uint32_t, Decoder::MaxInstructionRawWords> words {};
				EXIT_IF(index > UINT32_MAX / sizeof(uint32_t) - words.size() ||
				        address > UINT64_MAX - (uint64_t {index} + words.size()) * sizeof(uint32_t));
				uint32_t count = 1;
				Decoder::Instruction inst;
				for (;;) {
					if (!read_code(address + uint64_t {index} * sizeof(uint32_t), std::span(words).first(count)))
						EXIT("shader call at pc 0x%08x cannot read leaf code", call.pc);
					inst = {};
					Decoder::DecodeInstruction(words, 0u, inst);
					if (inst.word_count <= count) break;
					count = inst.word_count;
				}
				inst.pc = index * sizeof(uint32_t);
				if (Decoder::IsDirectBranch(inst.opcode)) inst.branch_target += inst.pc;
				index += inst.word_count;
				EXIT_NOT_IMPLEMENTED(inst.opcode == Decoder::Opcode::S_SWAPPC_B64 ||
				                     inst.opcode == Decoder::Opcode::S_GETPC_B64 ||
				                     inst.opcode == Decoder::Opcode::S_ENDPGM);
				function.push_back(inst);
				if (inst.opcode == Decoder::Opcode::S_SETPC_B64) break;
			}
		}
		const uint32_t function_size = function.back().pc + function.back().word_count * sizeof(uint32_t);
		EXIT_IF(function_pc > UINT32_MAX - function_size);
		const auto function_offset = static_cast<uint32_t>(linked.code.size());
		for (auto inst: function) {
			EXIT_IF(CFG::MayWriteScalarRegister(inst, call.dst.reg, source.wave_size) ||
			        CFG::MayWriteScalarRegister(inst, call.dst.reg + 1u, source.wave_size));
			for (uint32_t code = 0; code < site.preserved_registers.size(); ++code) {
				if (site.preserved_registers[code] &&
				    CFG::MayWriteScalarRegister(inst, code, source.wave_size))
					EXIT("shader call at pc 0x%08x clobbers scalar target dependency s%u", call.pc, code);
			}
			linked.code.insert(linked.code.end(), inst.raw, inst.raw + inst.word_count);
			if (inst.opcode == Decoder::Opcode::S_SETPC_B64) {
				EXIT_NOT_IMPLEMENTED(inst.src0.kind != Decoder::OperandKind::Sgpr || inst.src0.reg != call.dst.reg);
				inst.opcode = Decoder::Opcode::S_BRANCH;
				inst.branch_target = call.pc + call.word_count * sizeof(uint32_t);
			} else if (Decoder::IsDirectBranch(inst.opcode)) {
				EXIT_IF(inst.branch_target >= function_size);
				inst.branch_target += function_pc;
			}
			inst.pc += function_pc;
			linked.decoded.instructions.push_back(std::move(inst));
		}
		linked.functions.push_back({function_offset, function_size / 4u});
		linked.decoded.instructions[site.instruction].branch_target = function_pc;
		function_pc += function_size;
	}
	reads.resize(query_reads);
	for (size_t i = 0; i < source.calls.size(); ++i) {
		const auto preceding = std::span(source.calls).first(i);
		if (std::ranges::find(preceding, source.calls[i].address, &ShaderSource::Call::address) == preceding.end())
			reads.emplace_back(source.calls[i].address, linked.functions[i].size * sizeof(uint32_t));
	}
	linked.decoded.code = linked.code;
	linked.observed_function.resize(std::ranges::max_element(linked.functions, {},
	    &ShaderSource::Linked::Function::size)->size);

	source.linked = std::move(linked);
	++source.revision;
	return source.linked->decoded;
}

} // namespace Libs::Graphics::ShaderRecompiler

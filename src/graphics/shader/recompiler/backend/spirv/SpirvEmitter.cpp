#define SPV_ENABLE_UTILITY_CODE
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"

#include "common/assert.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvForwarding.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unordered_set>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

namespace {

// Debug check for malformed modules: instructions outside any function and result ids defined
// twice both crash some drivers instead of failing validation. Dumps the module and the emitter
// phase marks when found.
void CheckModuleStructure(const std::vector<uint32_t>& module, uint64_t hash,
                          const std::vector<std::pair<const char*, uint32_t>>& trace) {
	if (module.size() < 5) return;
	std::string problem;
	bool        in_function = false;
	bool        seen_function = false;
	std::unordered_set<uint32_t> results;
	for (size_t i = 5; i < module.size();) {
		const auto word = module[i];
		const auto wc   = word >> spv::WordCountShift;
		const auto op   = word & spv::OpCodeMask;
		if (wc == 0 || i + wc > module.size()) {
			problem = "bad word count";
			break;
		}
		if (op == spv::OpFunction) {
			if (in_function) { problem = "nested OpFunction"; break; }
			in_function    = true;
			seen_function  = true;
		} else if (op == spv::OpFunctionEnd) {
			if (!in_function) { problem = "OpFunctionEnd outside function"; break; }
			in_function = false;
		} else if (seen_function && !in_function) {
			problem = "instruction outside function";
			break;
		}
		bool has_result = false, has_type = false;
		spv::HasResultAndType(static_cast<spv::Op>(op), &has_result, &has_type);
		uint32_t at = static_cast<uint32_t>(i) + 1;
		if (has_type) at++;
		if (has_result && at < i + wc) {
			const auto id = module[at];
			if (id != 0 && !results.insert(id).second) {
				char buf[96];
				std::snprintf(buf, sizeof(buf), "result id %u defined twice (op %u at word %zu)", id, op, i);
				problem = buf;
				break;
			}
		}
		i += wc;
	}
	if (problem.empty() && in_function) problem = "unterminated function";
	if (problem.empty()) return;
	char path[260];
	std::snprintf(path, sizeof(path), "badmod_%016llx.spv", static_cast<unsigned long long>(hash));
	std::ofstream out(path, std::ios::binary);
	out.write(reinterpret_cast<const char*>(module.data()), module.size() * sizeof(uint32_t));
	out.close();
	std::snprintf(path, sizeof(path), "badmod_%016llx.txt", static_cast<unsigned long long>(hash));
	std::ofstream txt(path);
	txt << "problem: " << problem << "\nwords: " << module.size() << "\ntrace:\n";
	for (const auto& [name, words]: trace) txt << "  " << name << " " << words << "\n";
	LOGF("ShaderRecompiler SPIR-V structure check failed hash=0x%016llx: %s (dumped badmod_%016llx.spv)\n",
	     static_cast<unsigned long long>(hash), problem.c_str(),
	     static_cast<unsigned long long>(hash));
}

[[noreturn]] void Fail(const IR::Program& program, const char* reason) {
	EXIT("SPIR-V validation failed: hash=0x%016" PRIx64 " stage=%u reason=%s\n",
	     program.shader_hash, static_cast<unsigned>(program.stage), reason);
	std::abort();
}

} // namespace

bool UsesMipStats(const IR::Program& program) {
	if (program.stage != ShaderType::Pixel) {
		return false;
	}
	const auto& images = program.info.images;
	// Images whose T# the draw supplies; table elements and heap images have no field.
	const auto drawn = [&](uint32_t resource) {
		return resource < images.size() && !images[resource].heap &&
		       images[resource].table_capacity == 0u;
	};
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() != IR::ValueOpcode::ImageSampleRaw) {
				continue;
			}
			const auto index = inst.Flags<IR::MemoryFlags>().index;
			if (index >= program.memory_info.size()) {
				continue;
			}
			const auto resource = program.memory_info[index].resource;
			if (drawn(resource)) {
				return true;
			}
			if (resource < images.size() &&
			    std::ranges::any_of(images[resource].indirect_resources, drawn)) {
				return true;
			}
		}
	}
	return false;
}

std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  uint32_t push_data_start_dword, const Profile& profile,
                                  bool emit_debug_info,
                                  bool mip_stats_records, bool ray_stats) {
	using namespace Emitter;

	if (!program.srt_plan_complete || !program.resource_tracking_complete ||
	    !program.shader_info_complete) {
		Fail(program, "SPIR-V emitter requires a fully planned native shader program");
	}
	IR::ValidateProgram(program);
	program.bindings = {.push_data_start_dword = push_data_start_dword};
	EmitterState state(program, input_info, profile);
	if (emit_debug_info) {
		char name[64];
		std::snprintf(name, sizeof(name), "rdna2-%016" PRIx64 "-block-byte-pc-plus-one",
		              program.shader_hash);
		state.debug_source = state.builder.AddString(name);
		state.builder.EnableNames();
	}
	state.mip_stats_records     = mip_stats_records;
	state.ray_stats             = ray_stats && program.info.ray_query;
	const auto* workgroup = ShaderWorkgroupInput(program.stage, input_info);
	// (A lane-local wave64 program: one GCN lane per invocation, each 32-wide subgroup a half wave.)
	state.lane_count =
	    workgroup != nullptr && program.wave_size == 64u && workgroup->host_subgroup_size == 32u &&
	            !program.lane_local
	        ? 2u
	        : 1u;
	DefineModule(state);
	EmitProgram(state);
	state.builder.AddEntryPoint(ExecutionModelForStage(state.program.stage), state.main_func,
	                            "main", state.interface_variables);

	auto module = state.builder.Build();
	CheckModuleStructure(module, program.shader_hash, state.emit_trace);
	ForwardMaskedSelects(module, ForwardingMinBodyWords, state.fault_buffer_variable);
	return module;
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv

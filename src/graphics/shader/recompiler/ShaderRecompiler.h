#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERRECOMPILER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERRECOMPILER_H_

#include "common/common.h"
#include "common/stringUtils.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"

#include <array>
#include <bitset>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler {

struct CompileOptions {
	ShaderType                  stage           = ShaderType::Compute;
	uint32_t                    wave_size       = 64;
	uint32_t                    user_data_base  = 0;
	uint64_t                    shader_hash     = 0;
	bool                        dump_ir                    = true;
	bool                        emit_debug_info            = false;
	const Spirv::Profile*       profile                    = &Spirv::DefaultProfile;
	std::span<const uint32_t>   user_data;
	std::span<const uint32_t>   back_code;
	ShaderStageInputInfo        input_info;
};

struct TranslateResult {
	IR::Program program;
	std::string decoded_dump;
	std::string cfg_dump;
};

struct CompileResult {
	std::vector<uint32_t>  spirv;
	std::string            decoded_dump;
	std::string            ir_dump;
	IR::Program            program;
};

// Decoded source and typed scalar call queries are retained once per cache source.
// A shader whose only call goes through a table is split in programs that hold the functions of one
// group each. A lane belongs to the program that links its function, and the others leave it out,
// so that dispatching every program does what the shader does; the first one also has the lanes
// that make no call. Functions keep the place they were first seen at.
struct CallGroups {
	static constexpr uint32_t Max = ShaderComputeInputInfo::MaxCallGroups;
	std::vector<uint64_t>     functions;
	// Of the functions a table names, lanes call few. With a report, IR::CallReportWords words of
	// host memory the GPU writes, the first program holds no function and marks those its lanes
	// call; only they get a program. Without one every function the table names does.
	const volatile uint32_t* report         = nullptr;
	uint64_t                 report_address = 0; // On the device.
};

struct ShaderSource {
	// A call whose target the GPU loads from a table of records in a buffer (a call per material,
	// say). Every function the table names is linked, and the call site compares the target with
	// their addresses; a target none matches skips the call.
	struct CallTable {
		std::array<IR::Value, 4> descriptor; // The table's V#.
		uint32_t                 field = 0;  // Byte offset of the target in a record.
		uint32_t                 record_bytes =
		    0; // Record spacing the offset is known to keep; 0 takes the stride.
		// The byte offset is `start` plus multiples of the `steps`, which the SRT gives: a shader
		// that scales a material by the functions per material and adds its own function's place
		// reaches that function of each only. No steps: the spacing above.
		IR::Value              start;
		std::vector<IR::Value> steps;
		// Record values linked so far, sorted. They only grow, so a program settles on what the
		// table held over time instead of following each rewrite of it.
		std::vector<uint64_t> functions;
		std::vector<uint64_t> rejected;         // Not leaf functions this linker can inline.
		bool                  in_walk  = false; // Called on each triangle a BVH walk tests,
		bool                  hit_test = false; // and left out; see HitTests.
		uint32_t              records  = 0;     // Of the last read.
		uint64_t              base     = 0; // Where the last read found the table, and its size.
		uint64_t              bytes    = 0;
	};
	struct Call {
		uint32_t instruction;
		std::array<IR::Value, 2> target;
		std::bitset<128> preserved_registers;
		std::bitset<256> preserved_vectors; // VGPRs the target depends on that the call must keep.
		uint64_t address = 0;
		std::optional<CallTable> table;
	};
	struct Linked {
		// Table functions are code the guest does not rewrite: they are read once, when linked.
		struct Function {
			uint32_t offset;
			uint32_t size;
			uint64_t address = 0;
			bool     table   = false;
		};
		std::vector<uint32_t> code;
		Decoder::Program decoded;
		std::vector<Function> functions;
		std::vector<uint32_t> observed_function;
		std::vector<uint32_t> call_functions; // Per scalar call, its entry in functions.
	};
	std::shared_ptr<CallGroups>  groups; // Shared by the shader's programs; null for one program.
	uint32_t                     group = 0;
	std::bitset<CallGroups::Max> named_groups {1}; // The groups the table names functions of now.
	std::vector<uint32_t> code;
	Decoder::Program decoded;
	IR::ResourcePlan call_targets;
	std::vector<Call> calls;
	uint32_t unsupported_call_pc = UINT32_MAX;
	uint32_t wave_size = 64;
	std::optional<Linked> linked;
	uint64_t revision = 0;
	uint64_t                     hash     = 0; // Of the caller, for diagnostics.
	std::vector<std::pair<uint64_t, uint64_t>> reads;
};

[[nodiscard]] const char* StageName(ShaderType stage);
[[nodiscard]] ShaderSource PrepareShaderSource(std::span<const uint32_t> code,
	                                           const CompileOptions& options);
const Decoder::Program& RefreshShaderSource(ShaderSource& source, const IR::SrtRuntime& runtime);
[[nodiscard]] TranslateResult TranslateProgram(const Decoder::Program& decoded,
	                                           const CompileOptions& options);

[[nodiscard]] TranslateResult TranslateProgram(std::span<const uint32_t> code,
                                               const CompileOptions& options);
[[nodiscard]] CompileResult CompileProgram(TranslateResult translated,
                                           const CompileOptions& options,
                                           const IR::ResourceSpecialization& specialization,
	                                       IR::PushData::Window push_data = {});

} // namespace Libs::Graphics::ShaderRecompiler

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERRECOMPILER_H_ */

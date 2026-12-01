#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace Libs::Graphics {
struct ShaderTessellationInputInfo;
}

namespace Libs::Graphics::ShaderRecompiler {

struct CompileOptions;
namespace IR {
struct Program;
}

struct MergedHullHalves {
	std::vector<uint32_t> local;
	std::vector<uint32_t> control;
};

struct LocalRegisterRead {
	uint32_t operand = 0;
	uint32_t pc      = 0;

	bool operator==(const LocalRegisterRead&) const = default;
};

MergedHullHalves SplitMergedHullProgram(std::span<const uint32_t> code);

std::optional<LocalRegisterRead> FindLocalRegisterRead(std::span<const uint32_t>          local,
                                                       std::span<const uint32_t>          control,
                                                       const ShaderTessellationInputInfo& info);

void AnalyzeTessellationPrograms(std::span<const uint32_t> local, std::span<const uint32_t> control,
                                 ShaderTessellationInputInfo& info);
void LowerTessellationMemory(IR::Program& program, const CompileOptions& options);

} // namespace Libs::Graphics::ShaderRecompiler

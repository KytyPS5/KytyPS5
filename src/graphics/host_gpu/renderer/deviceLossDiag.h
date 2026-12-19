#pragma once

#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
struct ShaderCodeRange;

namespace DeviceLossDiag {

enum class Kind : uint8_t { Draw, DrawIndirect, Mesh, Dispatch, DispatchIndirect, Internal };

using ShaderHashes = std::array<uint64_t, 4>;

struct Progress {
	uint32_t started  = 0;
	uint32_t finished = 0;
};

[[nodiscard]] Progress CheckpointProgress(std::span<const vk::CheckpointDataNV> checkpoints);
[[nodiscard]] std::vector<uint32_t> ReadShaderCode(const ShaderCodeRange& range);

void     Init(GraphicContext& graphics);
void     Shutdown();
uint32_t Begin(vk::CommandBuffer buffer, Kind kind, ShaderHashes hashes, uint64_t tick);
uint32_t BeginInternal(vk::CommandBuffer buffer, const char* site);
void     End(vk::CommandBuffer buffer, uint32_t id);
void     Report(const char* operation);

} // namespace DeviceLossDiag

} // namespace Libs::Graphics

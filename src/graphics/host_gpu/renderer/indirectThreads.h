#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_INDIRECTTHREADS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_INDIRECTTHREADS_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <cstdint>

namespace Libs::Graphics {

class RenderContext;

// An indirect dispatch may give its size in threads, which Vulkan's takes in workgroups. The GPU
// turns one into the other, so that a size the GPU wrote does not have to reach the CPU first.
class IndirectThreads final {
public:
	explicit IndirectThreads(RenderContext& context);
	~IndirectThreads();
	KYTY_CLASS_NO_COPY(IndirectThreads);

	struct Arguments {
		vk::Buffer        buffer;
		uint64_t          offset  = 0;
		vk::DeviceAddress address = 0; // Of the two together.
		vk::DeviceAddress threads = 0; // Where the shader finds the size in threads.
	};
	// Records the conversion of the three sizes at guest_address.
	[[nodiscard]] Arguments Convert(uint64_t                       guest_address,
	                                const std::array<uint32_t, 3>& group_size);

private:
	RenderContext&     m_context;
	Buffer             m_arguments;
	uint32_t           m_slot = 0;
	vk::PipelineLayout m_layout;
	vk::Pipeline       m_pipeline;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_INDIRECTTHREADS_H_

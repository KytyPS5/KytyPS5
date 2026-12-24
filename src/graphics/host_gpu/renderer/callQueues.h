#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CALLQUEUES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CALLQUEUES_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <cstdint>

namespace Libs::Graphics {

class RenderContext;

// The queues of lanes behind the programs a dispatch is split into
// (ShaderRecompiler::IR::CallQueue).
class CallQueues final {
public:
	explicit CallQueues(RenderContext& context);
	~CallQueues();
	KYTY_CLASS_NO_COPY(CallQueues);

	// A dispatch begins: what its first program needs to write the functions of its lanes.
	void Begin() {
		m_number += 1u;
		m_sorted = false;
	}
	[[nodiscard]] vk::DeviceAddress Lanes() const { return m_lanes.BufferDeviceAddress(); }
	[[nodiscard]] uint32_t          Number() const;
	// Records the sort, once per dispatch, after the first program and before the first that takes
	// its lanes from a queue. The workgroups are those at the address, or else the ones given.
	void Sort(vk::DeviceAddress arguments, const std::array<uint32_t, 3>& groups,
	          uint32_t group_size);
	[[nodiscard]] vk::DeviceAddress Queues() const { return m_queues.BufferDeviceAddress(); }
	// Dispatches the bound program over the lanes of a slot.
	void Dispatch(vk::CommandBuffer command, uint32_t slot) const;

private:
	RenderContext&     m_context;
	Buffer             m_lanes;
	Buffer             m_queues;
	uint32_t           m_number = 0;
	bool               m_sorted = false;
	vk::PipelineLayout m_layout;
	vk::Pipeline       m_pipeline;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CALLQUEUES_H_

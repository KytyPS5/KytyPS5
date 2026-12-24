#include "graphics/host_gpu/renderer/callQueues.h"

#include "gpu_blit_shaders/gpu_call_queues_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <bit>
#include <utility>

namespace Libs::Graphics {
namespace {

using Queue = ShaderRecompiler::IR::CallQueue;

struct Push {
	uint64_t                lanes;
	uint64_t                queues;
	uint64_t                list;
	uint64_t                arguments;
	std::array<uint32_t, 3> groups;
	uint32_t                group_size;
	uint32_t                number;
	uint32_t                pass;
};

constexpr uint64_t PassesAt = 16; // In the header: the indirect dispatch over all lanes.

} // namespace

CallQueues::CallQueues(RenderContext& context)
    : m_context(context),
      m_lanes(context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::DeviceLocal, 0,
              AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress,
              uint64_t {Queue::MaxLanes} * sizeof(uint32_t)),
      m_queues(context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::DeviceLocal, 0,
               AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress,
               Queue::ListOffset + uint64_t {Queue::MaxLanes} * sizeof(uint32_t)) {
	auto& device = context.GetGraphics().device;
	SetVulkanObjectNameF(device, m_lanes.Handle(), "Called functions");
	SetVulkanObjectNameF(device, m_queues.Handle(), "Call queues");
	// No dispatch has the number zero.
	m_lanes.Fill(0, m_lanes.Size(), 0);
	const vk::PushConstantRange  range {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Push)};
	vk::PipelineLayoutCreateInfo layout {};
	layout.pushConstantRangeCount = 1;
	layout.pPushConstantRanges    = &range;
	RequireVulkanSuccess(device.createPipelineLayout(&layout, nullptr, &m_layout),
	                     "create call queue layout");
	m_pipeline =
	    CreateComputePipeline(device, GPU_CALL_QUEUES_SPV, m_layout, "create call queue pipeline");
	SetVulkanObjectNameF(device, m_pipeline, "Call queues");
}

CallQueues::~CallQueues() {
	auto& device = m_context.GetGraphics().device;
	device.destroyPipeline(m_pipeline, nullptr);
	device.destroyPipelineLayout(m_layout, nullptr);
}

void CallQueues::Begin() {
	m_sorted = false;
	m_number += 1u;
	// A number is what is left of a word beside the slot. Before they repeat, none is to be found.
	if (m_number > UINT32_MAX / Queue::Slots) {
		m_lanes.Fill(0, m_lanes.Size(), 0);
		m_number = 1u;
	}
}

uint32_t CallQueues::Number() const {
	return m_number << static_cast<uint32_t>(std::countr_zero(Queue::Slots));
}

void CallQueues::Sort(vk::DeviceAddress arguments, const std::array<uint32_t, 3>& groups,
                      uint32_t group_size) {
	if (std::exchange(m_sorted, true)) return;
	auto& scheduler = m_context.GetCommandScheduler();
	scheduler.EndRendering();
	const auto               command = scheduler.Current().Handle();
	const vk::MemoryBarrier2 between {.srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
	                                  .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
	                                  .dstStageMask  = vk::PipelineStageFlagBits2::eDrawIndirect |
	                                                   vk::PipelineStageFlagBits2::eComputeShader,
	                                  .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead |
	                                                   vk::AccessFlagBits2::eShaderRead |
	                                                   vk::AccessFlagBits2::eShaderWrite};
	vk::DependencyInfo       dependency {};
	dependency.memoryBarrierCount = 1;
	dependency.pMemoryBarriers    = &between;
	Push push {.lanes      = Lanes(),
	           .queues     = Queues(),
	           .list       = Queues() + Queue::ListOffset,
	           .arguments  = arguments,
	           .groups     = groups,
	           .group_size = group_size,
	           .number     = Number(),
	           .pass       = 0};
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	for (; push.pass < 4u; ++push.pass) {
		command.pushConstants(m_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
		if (push.pass % 2u == 0u) {
			command.dispatch(1, 1, 1);
		} else {
			command.dispatchIndirect(m_queues.Handle(), PassesAt);
		}
		command.pipelineBarrier2(dependency);
	}
}

void CallQueues::Dispatch(vk::CommandBuffer command, uint32_t slot) const {
	command.dispatchIndirect(m_queues.Handle(),
	                         Queue::HeaderSize + uint64_t {slot} * sizeof(Queue));
}

} // namespace Libs::Graphics

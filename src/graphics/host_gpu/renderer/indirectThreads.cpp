#include "graphics/host_gpu/renderer/indirectThreads.h"

#include "gpu_blit_shaders/gpu_indirect_threads_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <algorithm>

namespace Libs::Graphics {
namespace {

constexpr uint32_t SlotCount = 4096; // More than the frames in flight dispatch.
constexpr uint64_t SlotSize  = 32;
constexpr uint64_t ThreadsAt = 16;

struct Push {
	uint64_t                guest;
	uint64_t                host;
	std::array<uint32_t, 3> group_size;
};

} // namespace

IndirectThreads::IndirectThreads(RenderContext& context)
    : m_context(context),
      m_arguments(context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::DeviceLocal, 0,
                  AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, SlotCount * SlotSize) {
	auto& device = context.GetGraphics().device;
	SetVulkanObjectNameF(device, m_arguments.Handle(), "Indirect thread counts");
	const vk::PushConstantRange  range {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Push)};
	vk::PipelineLayoutCreateInfo layout {};
	layout.pushConstantRangeCount = 1;
	layout.pPushConstantRanges    = &range;
	RequireVulkanSuccess(device.createPipelineLayout(&layout, nullptr, &m_layout),
	                     "create indirect thread count layout");
	m_pipeline = CreateComputePipeline(device, GPU_INDIRECT_THREADS_SPV, m_layout,
	                                   "create indirect thread count pipeline");
	SetVulkanObjectNameF(device, m_pipeline, "Indirect thread counts");
}

IndirectThreads::~IndirectThreads() {
	auto& device = m_context.GetGraphics().device;
	device.destroyPipeline(m_pipeline, nullptr);
	device.destroyPipelineLayout(m_layout, nullptr);
}

IndirectThreads::Arguments IndirectThreads::Convert(uint64_t                       guest_address,
                                                    const std::array<uint32_t, 3>& group_size) {
	auto& scheduler = m_context.GetCommandScheduler();
	scheduler.EndRendering();
	const auto [guest, guest_offset] = m_context.GetBufferCache().ObtainBuffer(
	    guest_address, sizeof(vk::DispatchIndirectCommand), false);
	const auto offset = uint64_t {m_slot} * SlotSize;
	m_slot            = (m_slot + 1u) % SlotCount;

	Push push {.guest = guest->BufferDeviceAddress() + guest_offset,
	           .host  = m_arguments.BufferDeviceAddress() + offset};
	std::ranges::transform(group_size, push.group_size.begin(),
	                       [](uint32_t size) { return std::max(size, 1u); });

	const auto               command = scheduler.Current().Handle();
	const vk::MemoryBarrier2 after {.srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
	                                .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
	                                .dstStageMask  = vk::PipelineStageFlagBits2::eDrawIndirect |
	                                                 vk::PipelineStageFlagBits2::eComputeShader,
	                                .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead |
	                                                 vk::AccessFlagBits2::eShaderRead};
	vk::DependencyInfo       dependency {};
	dependency.memoryBarrierCount = 1;
	dependency.pMemoryBarriers    = &after;
	// The barrier after whatever wrote the guest's arguments covers their read here.
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	command.pushConstants(m_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	command.dispatch(1, 1, 1);
	command.pipelineBarrier2(dependency);
	const auto address = m_arguments.BufferDeviceAddress() + offset;
	return {m_arguments.Handle(), offset, address, address + ThreadsAt};
}

} // namespace Libs::Graphics

#include "graphics/host_gpu/renderer/image/blitHelper.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "gpu_blit_shaders/gpu_blit_color_to_ms_depth_spv.h"
#include "gpu_blit_shaders/gpu_blit_fs_triangle_spv.h"
#include "gpu_blit_shaders/gpu_htile_clear_spv.h"
#include "gpu_blit_shaders/gpu_htile_expand_depth_spv.h"
#include "gpu_blit_shaders/gpu_htile_from_depth_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/renderTarget.h"

#include <algorithm>
#include <array>

namespace Libs::Graphics {

namespace {

struct HtileClearPush {
	uint32_t first_word;
	uint32_t pitch_blocks;
	uint32_t slice_xor;
	uint32_t state_mask;
};

constexpr uint32_t HTILE_BLOCK_WIDTH = 1024;

uint32_t HtileSliceXor(uint32_t slice, uint32_t samples) {
	constexpr uint32_t HIGHEST_PIPE_BIT = 11;
	constexpr uint32_t PIPE_BITS        = 4;
	const uint32_t     skipped          = samples == 8 ? 1 : 0;
	uint32_t           result           = 0;
	for (uint32_t bit = 0; bit < PIPE_BITS - skipped; bit++) {
		result |= ((slice >> bit) & 1u) << (HIGHEST_PIPE_BIT - skipped - bit);
	}
	return result;
}

} // namespace

BlitHelper::BlitHelper(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_graphics(graphics), m_scheduler(scheduler) {
	vk::DescriptorSetLayoutBinding texture_binding {};
	texture_binding.binding         = 0;
	texture_binding.descriptorType  = vk::DescriptorType::eSampledImage;
	texture_binding.descriptorCount = 1;
	texture_binding.stageFlags      = vk::ShaderStageFlagBits::eFragment;

	vk::DescriptorSetLayoutCreateInfo descriptor_info {};
	descriptor_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	descriptor_info.bindingCount = 1;
	descriptor_info.pBindings    = &texture_binding;
	RequireVulkanSuccess(m_graphics.device.createDescriptorSetLayout(&descriptor_info, nullptr,
	                                                                 &m_descriptor_layout),
	                     "create BlitHelper descriptor layout");

	vk::PipelineLayoutCreateInfo layout_info {};
	layout_info.setLayoutCount = 1;
	layout_info.pSetLayouts    = &m_descriptor_layout;
	RequireVulkanSuccess(
	    m_graphics.device.createPipelineLayout(&layout_info, nullptr, &m_pipeline_layout),
	    "create BlitHelper pipeline layout");

	m_vertex_shader   = CompileSPV(GPU_BLIT_FS_TRIANGLE_SPV, m_graphics.device);
	m_fragment_shader = CompileSPV(GPU_BLIT_COLOR_TO_MS_DEPTH_SPV, m_graphics.device);

	texture_binding.descriptorType = vk::DescriptorType::eStorageBuffer;
	RequireVulkanSuccess(m_graphics.device.createDescriptorSetLayout(&descriptor_info, nullptr,
	                                                                 &m_htile_descriptor_layout),
	                     "create HTile clear descriptor layout");
	const vk::PushConstantRange push_range {vk::ShaderStageFlagBits::eFragment, 0,
	                                        sizeof(HtileClearPush)};
	layout_info.pSetLayouts            = &m_htile_descriptor_layout;
	layout_info.pushConstantRangeCount = 1;
	layout_info.pPushConstantRanges    = &push_range;
	RequireVulkanSuccess(
	    m_graphics.device.createPipelineLayout(&layout_info, nullptr, &m_htile_pipeline_layout),
	    "create HTile clear pipeline layout");
	m_htile_shader = CompileSPV(GPU_HTILE_CLEAR_SPV, m_graphics.device);

	std::array<vk::DescriptorSetLayoutBinding, 2> write_bindings {};
	write_bindings[0].binding         = 0;
	write_bindings[0].descriptorType  = vk::DescriptorType::eStorageBuffer;
	write_bindings[0].descriptorCount = 1;
	write_bindings[0].stageFlags      = vk::ShaderStageFlagBits::eCompute;
	write_bindings[1]                 = write_bindings[0];
	write_bindings[1].binding         = 1;
	write_bindings[1].descriptorType  = vk::DescriptorType::eSampledImage;
	descriptor_info.bindingCount      = static_cast<uint32_t>(write_bindings.size());
	descriptor_info.pBindings         = write_bindings.data();
	RequireVulkanSuccess(m_graphics.device.createDescriptorSetLayout(
	                         &descriptor_info, nullptr, &m_htile_write_descriptor_layout),
	                     "create HTile write descriptor layout");
	const vk::PushConstantRange write_push_range {vk::ShaderStageFlagBits::eCompute, 0,
	                                              sizeof(HtileWritePush)};
	layout_info.pSetLayouts         = &m_htile_write_descriptor_layout;
	layout_info.pPushConstantRanges = &write_push_range;
	RequireVulkanSuccess(m_graphics.device.createPipelineLayout(&layout_info, nullptr,
	                                                            &m_htile_write_pipeline_layout),
	                     "create HTile write pipeline layout");
}

BlitHelper::~BlitHelper() {
	for (const auto& pipeline: m_pipelines) {
		m_graphics.device.destroyPipeline(pipeline.handle, nullptr);
	}
	m_graphics.device.destroyPipeline(m_htile_expand_pipeline, nullptr);
	m_graphics.device.destroyPipeline(m_htile_write_pipeline, nullptr);
	m_graphics.device.destroyPipelineLayout(m_htile_write_pipeline_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(m_htile_write_descriptor_layout, nullptr);
	m_graphics.device.destroyShaderModule(m_htile_shader, nullptr);
	m_graphics.device.destroyPipelineLayout(m_htile_pipeline_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(m_htile_descriptor_layout, nullptr);
	m_graphics.device.destroyShaderModule(m_fragment_shader, nullptr);
	m_graphics.device.destroyShaderModule(m_vertex_shader, nullptr);
	m_graphics.device.destroyPipelineLayout(m_pipeline_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(m_descriptor_layout, nullptr);
}

vk::Pipeline BlitHelper::GetPipeline(PipelineKey key) {
	const auto cached = std::ranges::find(m_pipelines, key, &Pipeline::key);
	if (cached != m_pipelines.end()) {
		return cached->handle;
	}

	const auto samples = vulkan_sample_count(key.samples);
	EXIT_IF(samples == vk::SampleCountFlagBits {} || key.format == vk::Format::eUndefined);

	std::array<vk::PipelineShaderStageCreateInfo, 2> stages {};
	stages[0].stage  = vk::ShaderStageFlagBits::eVertex;
	stages[0].module = m_vertex_shader;
	stages[0].pName  = "main";
	stages[1].stage  = vk::ShaderStageFlagBits::eFragment;
	stages[1].module = key.htile_aspect ? m_htile_shader : m_fragment_shader;
	stages[1].pName  = "main";

	vk::PipelineVertexInputStateCreateInfo vertex_input {};
	vk::PipelineInputAssemblyStateCreateInfo input_assembly {};
	input_assembly.topology = vk::PrimitiveTopology::eTriangleList;
	vk::PipelineViewportStateCreateInfo viewport {};
	viewport.viewportCount = 1;
	viewport.scissorCount  = 1;
	vk::PipelineRasterizationStateCreateInfo rasterization {};
	rasterization.lineWidth = 1.0f;
	vk::PipelineMultisampleStateCreateInfo multisample {};
	multisample.rasterizationSamples = samples;
	vk::PipelineDepthStencilStateCreateInfo depth {};
	depth.depthTestEnable   = key.htile_aspect != vk::ImageAspectFlagBits::eStencil;
	depth.depthWriteEnable  = depth.depthTestEnable;
	depth.depthCompareOp   = vk::CompareOp::eAlways;
	depth.stencilTestEnable = key.htile_aspect == vk::ImageAspectFlagBits::eStencil;
	depth.front.passOp      = vk::StencilOp::eReplace;
	depth.front.compareOp   = vk::CompareOp::eAlways;
	depth.front.writeMask   = 0xffu;
	depth.back              = depth.front;
	vk::PipelineColorBlendStateCreateInfo color_blend {};
	const std::array dynamic_states {vk::DynamicState::eViewport, vk::DynamicState::eScissor,
	                                 vk::DynamicState::eStencilReference};
	vk::PipelineDynamicStateCreateInfo dynamic {};
	dynamic.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
	dynamic.pDynamicStates    = dynamic_states.data();

	vk::PipelineRenderingCreateInfo rendering {};
	const auto                      aspects = ImageAspectMask(key.format);
	if (aspects & vk::ImageAspectFlagBits::eDepth) {
		rendering.depthAttachmentFormat = key.format;
	}
	if (key.htile_aspect && (aspects & vk::ImageAspectFlagBits::eStencil)) {
		rendering.stencilAttachmentFormat = key.format;
	}

	vk::GraphicsPipelineCreateInfo create {};
	create.pNext               = &rendering;
	create.stageCount          = static_cast<uint32_t>(stages.size());
	create.pStages             = stages.data();
	create.pVertexInputState   = &vertex_input;
	create.pInputAssemblyState = &input_assembly;
	create.pViewportState      = &viewport;
	create.pRasterizationState = &rasterization;
	create.pMultisampleState   = &multisample;
	create.pDepthStencilState  = &depth;
	create.pColorBlendState    = &color_blend;
	create.pDynamicState       = &dynamic;
	create.layout              = key.htile_aspect ? m_htile_pipeline_layout : m_pipeline_layout;

	vk::Pipeline pipeline = nullptr;
	RequireVulkanSuccess(
	    m_graphics.device.createGraphicsPipelines(nullptr, 1, &create, nullptr, &pipeline),
	    "create color-to-MS-depth pipeline");
	m_pipelines.push_back({key, pipeline});
	return pipeline;
}

void BlitHelper::ReinterpretColorAsMsDepth(Image& source, Image& destination) {
	const auto& source_info      = source.info;
	const auto& destination_info = destination.info;
	EXIT_IF(DepthAspectTransferFormat(source_info.pixel_format) != vk::Format::eUndefined ||
	        DepthAspectTransferFormat(destination_info.pixel_format) == vk::Format::eUndefined ||
	        source_info.samples != 1 || destination_info.samples <= 1 ||
	        destination_info.samples > 4 || source.backing.image_type != vk::ImageType::e2D ||
	        destination.backing.image_type != vk::ImageType::e2D ||
	        source_info.extent.width != destination_info.extent.width ||
	        source_info.extent.height != destination_info.extent.height ||
	        source_info.extent.depth != 1 || destination_info.extent.depth != 1 ||
	        source.backing.image == nullptr || destination.backing.image == nullptr);
	m_scheduler.EndRendering();

	ImageViewInfo source_view_info {};
	source_view_info.format = source_info.pixel_format;
	source_view_info.type   = vk::ImageViewType::e2D;
	source_view_info.aspect = vk::ImageAspectFlagBits::eColor;
	source_view_info.usage  = vk::ImageUsageFlagBits::eSampled;
	const auto source_view  = source.FindView(source_view_info);

	ImageViewInfo destination_view_info {};
	destination_view_info.format = destination_info.pixel_format;
	destination_view_info.type   = vk::ImageViewType::e2D;
	destination_view_info.aspect = vk::ImageAspectFlagBits::eDepth;
	destination_view_info.usage  = vk::ImageUsageFlagBits::eDepthStencilAttachment;
	const auto destination_view  = destination.FindView(destination_view_info);

	auto& command_buffer = m_scheduler.Current();
	auto  command        = command_buffer.Handle();
	source.Transit(vk::ImageLayout::eShaderReadOnlyOptimal, vk::AccessFlagBits2::eShaderRead, {},
	               command);
	destination.Transit(ColorToMsDepthLayout, vk::AccessFlagBits2::eDepthStencilAttachmentWrite, {},
	                    command);

	vk::RenderingAttachmentInfo depth_attachment {};
	depth_attachment.imageView               = destination_view;
	depth_attachment.imageLayout             = ColorToMsDepthLayout;
	depth_attachment.loadOp                  = vk::AttachmentLoadOp::eClear;
	depth_attachment.storeOp                 = vk::AttachmentStoreOp::eStore;
	depth_attachment.clearValue.depthStencil = {0.0f, 0};

	vk::RenderingInfo rendering {};
	rendering.renderArea.extent = {destination_info.extent.width, destination_info.extent.height};
	rendering.layerCount        = 1;
	rendering.pDepthAttachment  = &depth_attachment;
	command.beginRendering(&rendering);

	vk::DescriptorImageInfo descriptor_image {};
	descriptor_image.imageView   = source_view;
	descriptor_image.imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
	vk::WriteDescriptorSet descriptor_write {};
	descriptor_write.dstBinding      = 0;
	descriptor_write.descriptorCount = 1;
	descriptor_write.descriptorType  = vk::DescriptorType::eSampledImage;
	descriptor_write.pImageInfo      = &descriptor_image;
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eGraphics, m_pipeline_layout, 0, 1,
	                             &descriptor_write);
	command.bindPipeline(
	    vk::PipelineBindPoint::eGraphics,
	    GetPipeline({destination_info.samples, destination_info.pixel_format, {}}));

	const vk::Viewport viewport {0.0f,
	                             0.0f,
	                             static_cast<float>(destination_info.extent.width),
	                             static_cast<float>(destination_info.extent.height),
	                             0.0f,
	                             1.0f};
	const vk::Rect2D   scissor {{0, 0},
	                            {destination_info.extent.width, destination_info.extent.height}};
	command.setViewport(0, 1, &viewport);
	command.setScissor(0, 1, &scissor);
	command.draw(3, 1, 0, 0);
	command.endRendering();
	// The helper pipeline has static state that invalidates the guest draw's dynamic state.
	m_scheduler.GetDynamicState().Invalidate();
}

void BlitHelper::ClearHtileTiles(Image& depth, uint32_t layer, const HtileSlice& htile,
                                 vk::ImageAspectFlags              aspects,
                                 const vk::ClearDepthStencilValue& clear) {
	constexpr uint32_t DEPTH_STATE_MASK   = 0x00fu;
	constexpr uint32_t STENCIL_STATE_MASK = 0x300u;
	const auto         format             = depth.backing.format;
	const auto         samples            = depth.backing.samples;
	const auto&        limits             = m_graphics.GetPhysicalDeviceProperties().limits;
	const auto         descriptor_offset  = Common::AlignDown(
	    htile.offset, std::max<uint64_t>(limits.minStorageBufferOffsetAlignment, 4));
	m_scheduler.EndRendering();
	const auto command = m_scheduler.Current().Handle();

	ImageViewInfo view_info {};
	view_info.format      = format;
	view_info.type        = vk::ImageViewType::e2D;
	view_info.aspect      = ImageAspectMask(format);
	view_info.base_level  = htile.level;
	view_info.base_layer  = layer;
	view_info.usage       = vk::ImageUsageFlagBits::eDepthStencilAttachment;
	const auto     view   = depth.FindView(view_info);
	constexpr auto layout = vk::ImageLayout::eDepthStencilAttachmentOptimal;
	depth.Transit(layout,
	              vk::AccessFlagBits2::eDepthStencilAttachmentRead |
	                  vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
	              {}, command);
	const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
	                                 .dstAccessMask = vk::AccessFlagBits::eShaderRead};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                        vk::PipelineStageFlagBits::eFragmentShader, {}, 1, &barrier, 0, nullptr,
	                        0, nullptr);

	vk::RenderingAttachmentInfo attachment {};
	attachment.imageView   = view;
	attachment.imageLayout = layout;
	attachment.loadOp      = vk::AttachmentLoadOp::eLoad;
	attachment.storeOp     = vk::AttachmentStoreOp::eStore;
	vk::RenderingInfo rendering {};
	rendering.renderArea.extent = htile.extent;
	rendering.layerCount        = 1;
	if (view_info.aspect & vk::ImageAspectFlagBits::eDepth) {
		rendering.pDepthAttachment = &attachment;
	}
	if (view_info.aspect & vk::ImageAspectFlagBits::eStencil) {
		rendering.pStencilAttachment = &attachment;
	}
	command.beginRendering(&rendering);

	const vk::DescriptorBufferInfo buffer_info {htile.buffer, descriptor_offset,
	                                            htile.offset - descriptor_offset + htile.size};
	vk::WriteDescriptorSet         write {};
	write.descriptorCount = 1;
	write.descriptorType  = vk::DescriptorType::eStorageBuffer;
	write.pBufferInfo     = &buffer_info;
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eGraphics, m_htile_pipeline_layout, 0, 1,
	                             &write);
	const auto         value = std::clamp(clear.depth, 0.0f, 1.0f);
	const vk::Viewport viewport {0.0f,
	                             0.0f,
	                             static_cast<float>(htile.extent.width),
	                             static_cast<float>(htile.extent.height),
	                             value,
	                             value};
	const vk::Rect2D   scissor {{0, 0}, htile.extent};
	command.setViewport(0, 1, &viewport);
	command.setScissor(0, 1, &scissor);
	command.setStencilReference(vk::StencilFaceFlagBits::eFrontAndBack, clear.stencil);
	for (const auto aspect: {vk::ImageAspectFlagBits::eDepth, vk::ImageAspectFlagBits::eStencil}) {
		if (!(aspects & aspect)) {
			continue;
		}
		const HtileClearPush push {
		    static_cast<uint32_t>((htile.offset - descriptor_offset) / sizeof(uint32_t)),
		    Common::AlignUp(htile.extent.width, HTILE_BLOCK_WIDTH) / HTILE_BLOCK_WIDTH,
		    HtileSliceXor(htile.slice, samples),
		    aspect == vk::ImageAspectFlagBits::eDepth ? DEPTH_STATE_MASK : STENCIL_STATE_MASK};
		command.bindPipeline(vk::PipelineBindPoint::eGraphics,
		                     GetPipeline({samples, format, aspect}));
		command.pushConstants(m_htile_pipeline_layout, vk::ShaderStageFlagBits::eFragment, 0,
		                      sizeof(push), &push);
		command.draw(3, 1, 0, 0);
	}
	command.endRendering();
	m_scheduler.GetDynamicState().Invalidate();
}

void BlitHelper::DispatchHtile(vk::Pipeline& pipeline, std::span<const uint32_t> code,
                               const HtileSlice& htile, const vk::DescriptorImageInfo* depth,
                               HtileWritePush push, vk::Extent2D groups) {
	if (pipeline == nullptr) {
		const auto                    module = CompileSPV(code, m_graphics.device);
		vk::ComputePipelineCreateInfo create {};
		create.stage.stage  = vk::ShaderStageFlagBits::eCompute;
		create.stage.module = module;
		create.stage.pName  = "main";
		create.layout       = m_htile_write_pipeline_layout;
		const auto result =
		    m_graphics.device.createComputePipelines(nullptr, 1, &create, nullptr, &pipeline);
		m_graphics.device.destroyShaderModule(module, nullptr);
		RequireVulkanSuccess(result, "create HTile compute pipeline");
	}
	const auto& limits            = m_graphics.GetPhysicalDeviceProperties().limits;
	const auto  descriptor_offset = Common::AlignDown(
	    htile.offset, std::max<uint64_t>(limits.minStorageBufferOffsetAlignment, 4));
	const auto        command = m_scheduler.Current().Handle();
	vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
	                           .dstAccessMask = vk::AccessFlagBits::eShaderRead |
	                                            vk::AccessFlagBits::eShaderWrite};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                        vk::PipelineStageFlagBits::eComputeShader, {}, 1, &barrier, 0, nullptr,
	                        0, nullptr);

	const vk::DescriptorBufferInfo        words {htile.buffer, descriptor_offset,
	                                             htile.offset - descriptor_offset + htile.size};
	std::array<vk::WriteDescriptorSet, 2> writes {};
	writes[0].descriptorCount = 1;
	writes[0].descriptorType  = vk::DescriptorType::eStorageBuffer;
	writes[0].pBufferInfo     = &words;
	writes[1].dstBinding      = 1;
	writes[1].descriptorCount = 1;
	writes[1].descriptorType  = vk::DescriptorType::eSampledImage;
	writes[1].pImageInfo      = depth;
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_htile_write_pipeline_layout, 0,
	                             depth != nullptr ? 2u : 1u, writes.data());
	push.first_word = static_cast<uint32_t>((htile.offset - descriptor_offset) / sizeof(uint32_t));
	command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
	command.pushConstants(m_htile_write_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
	                      sizeof(push), &push);
	command.dispatch(groups.width, groups.height, 1);
	barrier = {.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
	           .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
	                        vk::PipelineStageFlagBits::eAllCommands, {}, 1, &barrier, 0, nullptr, 0,
	                        nullptr);
}

void BlitHelper::WriteHtileRanges(Image& depth, uint32_t layer, const HtileSlice& htile,
                                  HtileLayout htile_layout) {
	constexpr uint32_t GROUP_PIXELS = 64;
	m_scheduler.EndRendering();
	ImageViewInfo view_info {};
	view_info.format      = depth.backing.format;
	view_info.type        = vk::ImageViewType::e2D;
	view_info.aspect      = vk::ImageAspectFlagBits::eDepth;
	view_info.base_level  = htile.level;
	view_info.base_layer  = layer;
	view_info.usage       = vk::ImageUsageFlagBits::eSampled;
	const auto     view   = depth.FindView(view_info);
	constexpr auto layout = vk::ImageLayout::eDepthStencilReadOnlyOptimal;
	depth.Transit(layout, vk::AccessFlagBits2::eShaderRead, {}, m_scheduler.Current().Handle());
	const vk::DescriptorImageInfo image {nullptr, view, layout};
	DispatchHtile(
	    m_htile_write_pipeline, GPU_HTILE_FROM_DEPTH_SPV, htile, &image,
	    {.pitch_blocks = Common::AlignUp(htile.extent.width, HTILE_BLOCK_WIDTH) / HTILE_BLOCK_WIDTH,
	     .slice_xor    = HtileSliceXor(htile.slice, depth.backing.samples),
	     .layout       = htile_layout,
	     .extent       = htile.extent},
	    {Common::AlignUp(htile.extent.width, GROUP_PIXELS) / GROUP_PIXELS,
	     Common::AlignUp(htile.extent.height, GROUP_PIXELS) / GROUP_PIXELS});
}

void BlitHelper::ExpandHtileDepth(const HtileSlice& htile) {
	constexpr uint64_t GROUP_BYTES = 64 * sizeof(uint32_t);
	m_scheduler.EndRendering();
	DispatchHtile(
	    m_htile_expand_pipeline, GPU_HTILE_EXPAND_DEPTH_SPV, htile, nullptr, {},
	    {static_cast<uint32_t>(Common::AlignUp(htile.size, GROUP_BYTES) / GROUP_BYTES), 1});
}

} // namespace Libs::Graphics

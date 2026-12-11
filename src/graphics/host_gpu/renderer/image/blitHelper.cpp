#include "graphics/host_gpu/renderer/image/blitHelper.h"

#include "common/assert.h"
#include "gpu_blit_shaders/gpu_blit_color_to_ms_depth_spv.h"
#include "gpu_blit_shaders/gpu_blit_fs_triangle_spv.h"
#include "gpu_blit_shaders/gpu_blit_ms_copy_float_depth_spv.h"
#include "gpu_blit_shaders/gpu_blit_ms_copy_float_uint_spv.h"
#include "gpu_blit_shaders/gpu_blit_ms_copy_uint_depth_spv.h"
#include "gpu_blit_shaders/gpu_blit_ms_copy_uint_uint_spv.h"
#include "gpu_blit_shaders/gpu_blit_ms_depth_to_color_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/renderTarget.h"

#include <algorithm>
#include <array>

namespace Libs::Graphics {

namespace {

// Push constants shared by the gpu_blit_ms_copy variants; values match the shader.
struct MsaaCopyParams {
	uint32_t src_transform;
	uint32_t dst_transform;
	uint32_t src_kind;
	uint32_t dst_kind;
};
static_assert(sizeof(MsaaCopyParams) == 16);

// Push constants for gpu_blit_ms_depth_to_color; values match the shader.
struct MsaaDepthToColorParams {
	uint32_t sample_index;
	uint32_t _pad0;
	uint32_t _pad1;
	uint32_t _pad2;
};
static_assert(sizeof(MsaaDepthToColorParams) == 16);

enum class MsaaKind : uint8_t { Color, Depth32, Depth16, Depth24, Stencil8 };

[[nodiscard]] MsaaKind MsaaKindOf(vk::Format format) {
	switch (DepthAspectTransferFormat(format)) {
		case vk::Format::eD32Sfloat: return MsaaKind::Depth32;
		case vk::Format::eD16Unorm: return MsaaKind::Depth16;
		case vk::Format::eX8D24UnormPack32: return MsaaKind::Depth24;
		default: break;
	}
	return ImageAspectMask(format) == vk::ImageAspectFlagBits::eStencil ? MsaaKind::Stencil8
	                                                                    : MsaaKind::Color;
}

[[nodiscard]] uint32_t MsaaKindId(MsaaKind kind) {
	switch (kind) {
		case MsaaKind::Depth32: return 0;
		case MsaaKind::Depth16: return 1;
		case MsaaKind::Depth24: return 2;
		case MsaaKind::Stencil8: return 3;
		default: return 0;
	}
}

// A color image can be sampled and attached through any uint format of the same texel size,
// which makes the copy a bit-exact reinterpretation.
[[nodiscard]] vk::Format UintTexelFormat(uint32_t bytes) {
	switch (bytes) {
		case 1: return vk::Format::eR8Uint;
		case 2: return vk::Format::eR16Uint;
		case 4: return vk::Format::eR32Uint;
		case 8: return vk::Format::eR32G32Uint;
		case 16: return vk::Format::eR32G32B32A32Uint;
		default: EXIT("BlitHelper: unsupported multisample copy texel size %u\n", bytes);
	}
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

	vk::PushConstantRange push_range {};
	push_range.stageFlags = vk::ShaderStageFlagBits::eFragment;
	push_range.offset     = 0;
	push_range.size       = sizeof(MsaaCopyParams);

	vk::PipelineLayoutCreateInfo layout_info {};
	layout_info.setLayoutCount        = 1;
	layout_info.pSetLayouts           = &m_descriptor_layout;
	layout_info.pushConstantRangeCount = 1;
	layout_info.pPushConstantRanges   = &push_range;
	RequireVulkanSuccess(
	    m_graphics.device.createPipelineLayout(&layout_info, nullptr, &m_pipeline_layout),
	    "create BlitHelper pipeline layout");

	m_vertex_shader   = CompileSPV(GPU_BLIT_FS_TRIANGLE_SPV, m_graphics.device);
	m_fragment_shader = CompileSPV(GPU_BLIT_COLOR_TO_MS_DEPTH_SPV, m_graphics.device);
	m_ms_shaders      = {CompileSPV(GPU_BLIT_MS_COPY_UINT_UINT_SPV, m_graphics.device),
	                     CompileSPV(GPU_BLIT_MS_COPY_FLOAT_UINT_SPV, m_graphics.device),
	                     CompileSPV(GPU_BLIT_MS_COPY_UINT_DEPTH_SPV, m_graphics.device),
	                     CompileSPV(GPU_BLIT_MS_COPY_FLOAT_DEPTH_SPV, m_graphics.device),
	                     CompileSPV(GPU_BLIT_MS_DEPTH_TO_COLOR_SPV, m_graphics.device)};
}

BlitHelper::~BlitHelper() {
	for (const auto& pipeline: m_pipelines) {
		m_graphics.device.destroyPipeline(pipeline.handle, nullptr);
	}
	for (const auto shader: m_ms_shaders) {
		m_graphics.device.destroyShaderModule(shader, nullptr);
	}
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

	const bool color_dst = key.pass == Pass::MsaaUintToUint || key.pass == Pass::MsaaFloatToUint ||
	                       key.pass == Pass::MsaaDepthToColor;
	const bool depth_dst = !color_dst;
	const auto samples   = vulkan_sample_count(key.samples);
	EXIT_IF(samples == vk::SampleCountFlagBits {} || key.format == vk::Format::eUndefined);

	std::array<vk::PipelineShaderStageCreateInfo, 2> stages {};
	stages[0].stage  = vk::ShaderStageFlagBits::eVertex;
	stages[0].module = m_vertex_shader;
	stages[0].pName  = "main";
	stages[1].stage  = vk::ShaderStageFlagBits::eFragment;
	stages[1].module = key.pass == Pass::ColorToMsDepth
	                       ? m_fragment_shader
	                       : m_ms_shaders[static_cast<size_t>(key.pass) -
	                                       static_cast<size_t>(Pass::ColorToMsDepth) - 1u];
	stages[1].pName = "main";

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
	if (key.pass > Pass::ColorToMsDepth && key.pass < Pass::MsaaDepthToColor) {
		multisample.sampleShadingEnable = VK_TRUE;
		multisample.minSampleShading    = 1.0f;
	}
	vk::PipelineDepthStencilStateCreateInfo depth {};
	depth.depthTestEnable  = depth_dst ? VK_TRUE : VK_FALSE;
	depth.depthWriteEnable = depth_dst ? VK_TRUE : VK_FALSE;
	depth.depthCompareOp   = vk::CompareOp::eAlways;
	vk::PipelineColorBlendAttachmentState color_write {};
	color_write.colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
	                             vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
	vk::PipelineColorBlendStateCreateInfo color_blend {};
	if (color_dst) {
		color_blend.attachmentCount = 1;
		color_blend.pAttachments    = &color_write;
	}
	const std::array dynamic_states {vk::DynamicState::eViewport, vk::DynamicState::eScissor};
	vk::PipelineDynamicStateCreateInfo dynamic {};
	dynamic.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
	dynamic.pDynamicStates    = dynamic_states.data();

	vk::PipelineRenderingCreateInfo rendering {};
	if (color_dst) {
		rendering.colorAttachmentCount    = 1;
		rendering.pColorAttachmentFormats = &key.format;
	} else {
		rendering.depthAttachmentFormat = key.format;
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
	create.layout              = m_pipeline_layout;

	vk::Pipeline pipeline = nullptr;
	RequireVulkanSuccess(
	    m_graphics.device.createGraphicsPipelines(nullptr, 1, &create, nullptr, &pipeline),
	    "create BlitHelper pipeline");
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
	command.bindPipeline(vk::PipelineBindPoint::eGraphics,
	                     GetPipeline({Pass::ColorToMsDepth, destination_info.samples,
	                                  destination_info.pixel_format}));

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

void BlitHelper::CopyMsaa(Image& source, Image& destination) {
	const auto& src      = source.backing;
	const auto& dst      = destination.backing;
	const auto& src_info = source.info;
	const auto& dst_info = destination.info;
	EXIT_IF(src.samples == 1 || src.samples != dst.samples ||
	        src.image_type != vk::ImageType::e2D || dst.image_type != vk::ImageType::e2D ||
	        src.mip_levels != 1 || dst.mip_levels != 1 ||
	        src.extent.width != dst.extent.width || src.extent.height != dst.extent.height ||
	        src_info.IsBlock() || dst_info.IsBlock() ||
	        src.image == nullptr || dst.image == nullptr);
	const auto src_kind = MsaaKindOf(src.format);
	const auto dst_kind = MsaaKindOf(dst.format);
	// Stencil values cannot be written by a fragment shader.
	EXIT_IF(dst_kind == MsaaKind::Stencil8);

	const auto transfer_bytes = [](vk::Format format, uint32_t bytes_per_block) {
		const auto transfer = DepthStencilTransferBytes(format);
		return transfer != 0 ? transfer : bytes_per_block;
	};
	const uint32_t src_bytes = transfer_bytes(src.format, src_info.bytes_per_block);
	const uint32_t dst_bytes = transfer_bytes(dst.format, dst_info.bytes_per_block);
	const bool     src_color = src_kind == MsaaKind::Color;
	const bool     dst_color = dst_kind == MsaaKind::Color;
	// Depth<->depth pairs convert by value in the shader; every other pair must match the
	// byte size that the buffer copy path would have required.
	if (src_color || dst_color) {
		EXIT_IF(src_bytes != dst_bytes);
	}
	const uint32_t color_bytes = src_color ? src_bytes : dst_bytes;
	const auto     uint_format =
	    (src_color || dst_color) ? UintTexelFormat(color_bytes) : vk::Format::eUndefined;
	if (uint_format != vk::Format::eUndefined) {
		// Integer formats may only support single-sample views on some devices; the sampled
		// source view and the color attachment view are limited independently.
		const auto sample_count = vulkan_sample_count(src.samples);
		for (const auto usage : {vk::ImageUsageFlagBits::eSampled,
		                         vk::ImageUsageFlagBits::eColorAttachment}) {
			vk::ImageFormatProperties properties {};
			EXIT_IF(m_graphics.GetImageFormatProperties(uint_format, vk::ImageType::e2D,
			                                            vk::ImageTiling::eOptimal, usage, {},
			                                            &properties) != vk::Result::eSuccess ||
			        (properties.sampleCounts & sample_count) == vk::SampleCountFlags {});
		}
	}

	const Pass pass = dst_color ? (src_color ? Pass::MsaaUintToUint : Pass::MsaaFloatToUint)
	                            : (src_color ? Pass::MsaaUintToDepth : Pass::MsaaFloatToDepth);
	const auto attach_format = dst_color ? uint_format : dst.format;

	m_scheduler.EndRendering();
	auto command = m_scheduler.Current().Handle();
	source.Transit(source.ReadLayout(), vk::AccessFlagBits2::eShaderRead, {}, command);
	destination.Transit(dst_color ? vk::ImageLayout::eColorAttachmentOptimal : ColorToMsDepthLayout,
	                    dst_color ? vk::AccessFlagBits2::eColorAttachmentWrite
	                              : vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
	                    {}, command);

	const auto pipeline = GetPipeline({pass, src.samples, attach_format});
	const uint32_t layers = std::min(src.layers, dst.layers);
	EXIT_IF(layers == 0);
	const vk::Viewport viewport {0.0f,
	                             0.0f,
	                             static_cast<float>(src.extent.width),
	                             static_cast<float>(src.extent.height),
	                             0.0f,
	                             1.0f};
	const vk::Rect2D   scissor {{0, 0}, {src.extent.width, src.extent.height}};
	const MsaaCopyParams params {static_cast<uint32_t>(src_info.GetColorTransform()),
	                            static_cast<uint32_t>(dst_info.GetColorTransform()),
	                            MsaaKindId(src_kind),
	                            MsaaKindId(dst_kind)};

	for (uint32_t layer = 0; layer < layers; layer++) {
		ImageViewInfo source_view_info {};
		source_view_info.type        = vk::ImageViewType::e2D;
		source_view_info.base_layer  = layer;
		source_view_info.layer_count = 1;
		if (src_color) {
			source_view_info.format = uint_format;
			source_view_info.aspect = vk::ImageAspectFlagBits::eColor;
		} else {
			source_view_info.format = src.format;
			source_view_info.aspect = src_kind == MsaaKind::Stencil8
			                               ? vk::ImageAspectFlagBits::eStencil
			                               : vk::ImageAspectFlagBits::eDepth;
		}
		const auto source_view = source.FindView(source_view_info);

		ImageViewInfo destination_view_info {};
		destination_view_info.type        = vk::ImageViewType::e2D;
		destination_view_info.base_layer  = layer;
		destination_view_info.layer_count = 1;
		if (dst_color) {
			destination_view_info.format = uint_format;
			destination_view_info.aspect = vk::ImageAspectFlagBits::eColor;
			destination_view_info.usage  = vk::ImageUsageFlagBits::eColorAttachment;
		} else {
			destination_view_info.format = dst.format;
			destination_view_info.aspect = vk::ImageAspectFlagBits::eDepth;
			destination_view_info.usage  = vk::ImageUsageFlagBits::eDepthStencilAttachment;
		}
		const auto destination_view = destination.FindView(destination_view_info);

		vk::RenderingAttachmentInfo attachment {};
		attachment.imageView   = destination_view;
		attachment.imageLayout = dst_color ? vk::ImageLayout::eColorAttachmentOptimal
		                                    : ColorToMsDepthLayout;
		attachment.loadOp      = vk::AttachmentLoadOp::eDontCare;
		attachment.storeOp     = vk::AttachmentStoreOp::eStore;

		vk::RenderingInfo rendering {};
		rendering.renderArea.extent = {src.extent.width, src.extent.height};
		rendering.layerCount        = 1;
		if (dst_color) {
			rendering.colorAttachmentCount = 1;
			rendering.pColorAttachments    = &attachment;
		} else {
			rendering.pDepthAttachment = &attachment;
		}
		command.beginRendering(&rendering);

		vk::DescriptorImageInfo descriptor_image {};
		descriptor_image.imageView   = source_view;
		descriptor_image.imageLayout = source.ReadLayout();
		vk::WriteDescriptorSet descriptor_write {};
		descriptor_write.dstBinding      = 0;
		descriptor_write.descriptorCount = 1;
		descriptor_write.descriptorType  = vk::DescriptorType::eSampledImage;
		descriptor_write.pImageInfo      = &descriptor_image;
		command.pushDescriptorSetKHR(vk::PipelineBindPoint::eGraphics, m_pipeline_layout, 0, 1,
		                             &descriptor_write);
		command.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
		command.pushConstants(m_pipeline_layout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(params),
		                      &params);
		command.setViewport(0, 1, &viewport);
		command.setScissor(0, 1, &scissor);
		command.draw(3, 1, 0, 0);
		command.endRendering();
	}
	// The helper pipeline has static state that invalidates the guest draw's dynamic state.
	m_scheduler.GetDynamicState().Invalidate();
}

void BlitHelper::CopyMsaaDepthToColor(Image& source, Image& destination, uint32_t sample,
                                      vk::Rect2D region, uint32_t destination_level,
                                      uint32_t source_layer, uint32_t destination_layer) {
	const auto& src      = source.backing;
	const auto& dst      = destination.backing;
	const auto& src_info = source.info;
	const auto& dst_info = destination.info;
	const auto  dst_width  = std::max(dst.extent.width >> destination_level, 1u);
	const auto  dst_height = std::max(dst.extent.height >> destination_level, 1u);
	EXIT_IF(src.samples == 1 || dst.samples != 1 ||
	        src.image_type != vk::ImageType::e2D || dst.image_type != vk::ImageType::e2D ||
	        src.mip_levels != 1 || destination_level >= dst.mip_levels ||
	        src.extent.width != dst_width || src.extent.height != dst_height ||
	        src_info.IsBlock() || dst_info.IsBlock() ||
	        DepthAspectTransferFormat(src.format) == vk::Format::eUndefined ||
	        ImageAspectMask(dst.format) != vk::ImageAspectFlagBits::eColor ||
	        source_layer >= src.layers || destination_layer >= dst.layers ||
	        src.image == nullptr || dst.image == nullptr);
	const uint32_t src_samples = static_cast<uint32_t>(src.samples);
	sample                  = std::min(sample, src_samples - 1u);

	m_scheduler.EndRendering();
	auto command = m_scheduler.Current().Handle();
	source.Transit(vk::ImageLayout::eShaderReadOnlyOptimal, vk::AccessFlagBits2::eShaderRead, {},
	               command);
	destination.Transit(vk::ImageLayout::eColorAttachmentOptimal,
	                    vk::AccessFlagBits2::eColorAttachmentWrite, {}, command);

	ImageViewInfo source_view_info {};
	source_view_info.format     = src.format;
	source_view_info.type       = vk::ImageViewType::e2D;
	source_view_info.aspect     = vk::ImageAspectFlagBits::eDepth;
	source_view_info.base_layer = source_layer;
	source_view_info.layer_count = 1;
	source_view_info.usage      = vk::ImageUsageFlagBits::eSampled;
	const auto source_view      = source.FindView(source_view_info);

	ImageViewInfo destination_view_info {};
	destination_view_info.format      = dst.format;
	destination_view_info.type        = vk::ImageViewType::e2D;
	destination_view_info.aspect      = vk::ImageAspectFlagBits::eColor;
	destination_view_info.base_level  = destination_level;
	destination_view_info.base_layer  = destination_layer;
	destination_view_info.layer_count = 1;
	destination_view_info.usage       = vk::ImageUsageFlagBits::eColorAttachment;
	const auto destination_view       = destination.FindView(destination_view_info);

	vk::RenderingAttachmentInfo attachment {};
	attachment.imageView   = destination_view;
	attachment.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
	attachment.loadOp      = vk::AttachmentLoadOp::eDontCare;
	attachment.storeOp     = vk::AttachmentStoreOp::eStore;

	vk::RenderingInfo rendering {};
	rendering.renderArea = region;
	rendering.layerCount = 1;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments    = &attachment;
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
	command.bindPipeline(vk::PipelineBindPoint::eGraphics,
	                     GetPipeline({Pass::MsaaDepthToColor, 1, dst.format}));
	const MsaaDepthToColorParams params {sample, 0, 0, 0};
	command.pushConstants(m_pipeline_layout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(params),
	                      &params);
	const vk::Viewport viewport {static_cast<float>(region.offset.x),
	                             static_cast<float>(region.offset.y),
	                             static_cast<float>(region.extent.width),
	                             static_cast<float>(region.extent.height),
	                             0.0f,
	                             1.0f};
	command.setViewport(0, 1, &viewport);
	command.setScissor(0, 1, &region);
	command.draw(3, 1, 0, 0);
	command.endRendering();
	// The helper pipeline has static state that invalidates the guest draw's dynamic state.
	m_scheduler.GetDynamicState().Invalidate();
}

} // namespace Libs::Graphics

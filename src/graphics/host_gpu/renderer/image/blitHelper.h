#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <compare>
#include <string_view>
#include <vector>
#include <vulkan/vulkan_format_traits.hpp>

namespace Libs::Graphics {

class CommandScheduler;
class Image;
struct GraphicContext;

class BlitHelper final {
public:
	inline static constexpr auto ColorToMsDepthLayout =
	    vk::ImageLayout::eDepthStencilAttachmentOptimal;

	BlitHelper(GraphicContext& graphics, CommandScheduler& scheduler);
	~BlitHelper();
	KYTY_CLASS_NO_COPY(BlitHelper);

	enum class FirstSampleClass : uint8_t { Float, Uint, Sint };

	[[nodiscard]] static constexpr FirstSampleClass FirstSampleClassOf(vk::Format format) {
		const std::string_view numeric = vk::componentNumericFormat(format, 0);
		return numeric == "UINT"   ? FirstSampleClass::Uint
		       : numeric == "SINT" ? FirstSampleClass::Sint
		                           : FirstSampleClass::Float;
	}

	void ReinterpretColorAsMsDepth(Image& source, Image& destination);
	void CopyFirstSample(Image& source, Image& destination, uint32_t base_layer,
	                     uint32_t layer_count);

private:
	enum class Pass : uint8_t {
		ColorToMsDepth,
		FirstSampleFloat,
		FirstSampleUint,
		FirstSampleSint
	};

	struct PipelineKey {
		Pass       pass    = Pass::ColorToMsDepth;
		uint32_t   samples = 1;
		vk::Format format  = vk::Format::eUndefined;

		auto operator<=>(const PipelineKey&) const = default;
	};

	struct Pipeline {
		PipelineKey  key;
		vk::Pipeline handle = nullptr;
	};

	[[nodiscard]] vk::Pipeline GetPipeline(PipelineKey key);

	GraphicContext&         m_graphics;
	CommandScheduler&       m_scheduler;
	vk::DescriptorSetLayout m_descriptor_layout = nullptr;
	vk::PipelineLayout      m_pipeline_layout   = nullptr;
	vk::ShaderModule        m_vertex_shader     = nullptr;
	vk::ShaderModule        m_fragment_shader   = nullptr;
	std::array<vk::ShaderModule, 3> m_first_sample_shaders {};
	std::vector<Pipeline>   m_pipelines;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <compare>
#include <span>
#include <vector>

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

	void ReinterpretColorAsMsDepth(Image& source, Image& destination);

	struct HtileSlice {
		vk::Buffer   buffer;
		uint64_t     offset = 0;
		uint64_t     size   = 0;
		vk::Extent2D extent;
		uint32_t     slice = 0;
		uint32_t     level = 0;
	};

	enum class HtileLayout : uint32_t { DepthOnly, LowestBase, HighestBase };

	void ClearHtileTiles(Image& depth, uint32_t layer, const HtileSlice& htile,
	                     vk::ImageAspectFlags aspects, const vk::ClearDepthStencilValue& clear);
	void WriteHtileRanges(Image& depth, uint32_t layer, const HtileSlice& htile,
	                      HtileLayout htile_layout);
	void ExpandHtileDepth(const HtileSlice& htile);

private:
	struct HtileWritePush {
		uint32_t     first_word   = 0;
		uint32_t     pitch_blocks = 0;
		uint32_t     slice_xor    = 0;
		HtileLayout  layout       = HtileLayout::DepthOnly;
		vk::Extent2D extent;
	};

	struct PipelineKey {
		uint32_t             samples = 1;
		vk::Format           format  = vk::Format::eUndefined;
		vk::ImageAspectFlags htile_aspect;

		auto operator<=>(const PipelineKey&) const = default;
	};

	struct Pipeline {
		PipelineKey  key;
		vk::Pipeline handle = nullptr;
	};

	[[nodiscard]] vk::Pipeline GetPipeline(PipelineKey key);
	void DispatchHtile(vk::Pipeline& pipeline, std::span<const uint32_t> code,
	                   const HtileSlice& htile, const vk::DescriptorImageInfo* depth,
	                   HtileWritePush push, vk::Extent2D groups);

	GraphicContext&         m_graphics;
	CommandScheduler&       m_scheduler;
	vk::DescriptorSetLayout m_descriptor_layout = nullptr;
	vk::PipelineLayout      m_pipeline_layout   = nullptr;
	vk::ShaderModule        m_vertex_shader     = nullptr;
	vk::ShaderModule        m_fragment_shader   = nullptr;
	vk::DescriptorSetLayout m_htile_descriptor_layout       = nullptr;
	vk::PipelineLayout      m_htile_pipeline_layout         = nullptr;
	vk::ShaderModule        m_htile_shader                  = nullptr;
	vk::DescriptorSetLayout m_htile_write_descriptor_layout = nullptr;
	vk::PipelineLayout      m_htile_write_pipeline_layout   = nullptr;
	vk::Pipeline            m_htile_write_pipeline          = nullptr;
	vk::Pipeline            m_htile_expand_pipeline         = nullptr;
	std::vector<Pipeline>   m_pipelines;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_

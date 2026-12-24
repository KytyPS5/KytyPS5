#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/file.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>

#include <queue>

#include <span>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

class Buffer;
class CommandScheduler;

struct GraphicContext;
struct ShaderParams;
class CommandBuffer;

namespace ShaderRecompiler {
struct CompileOptions;
struct CallGroups;
struct ShaderSource;
struct TranslateResult;
} // namespace ShaderRecompiler

namespace ShaderRecompiler::IR {
class ImageHeapSource;
} // namespace ShaderRecompiler::IR

namespace ShaderRecompiler::Spirv {
struct Profile;
} // namespace ShaderRecompiler::Spirv

#pragma pack(push, 1)

struct PipelineStaticParameters {
	bool                       negative_one_to_one      = false;
	bool                       depth_clip_enable        = true;
	vk::PrimitiveTopology      topology                 = vk::PrimitiveTopology::ePointList;
	// 0 without tessellation, 3 for a rectangle list, else the input control points.
	uint32_t                   patch_control_points     = 0;
	bool                       primitive_restart_enable = false;
	uint32_t                   samples                  = 1;
	bool                       sample_shading_enable    = false;
	bool                       alpha_to_coverage_enable = false;
	uint32_t                   color_mask[RENDER_COLOR_ATTACHMENTS_MAX]           = {};
	bool                       provoking_vtx_last                                 = false;
	vk::PolygonMode            polygon_mode                                       = vk::PolygonMode::eFill;
	uint8_t                    color_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	uint8_t                    alpha_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	bool                       separate_alpha_blend[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	bool                       blend_enable[RENDER_COLOR_ATTACHMENTS_MAX]         = {};
};

struct PipelineRenderingState {
	std::array<vk::Format, RENDER_COLOR_ATTACHMENTS_MAX> color_formats {};
	vk::Format                                           depth_format   = vk::Format::eUndefined;
	vk::Format                                           stencil_format = vk::Format::eUndefined;
	uint32_t                                             color_count    = 0;
};

struct PipelineVertexInputState {
	struct Binding {
		uint32_t stride   = 0;
		uint8_t  instance = 0;
	};
	struct Attribute {
		uint32_t offset  = 0;
		uint8_t  binding = 0;
		uint8_t  format  = 0; // Guest buffer format.
	};

	std::array<Binding, ShaderVertexInputInfo::RES_MAX>   bindings {};
	std::array<Attribute, ShaderVertexInputInfo::RES_MAX> attributes {};
	uint8_t                                               binding_count   = 0;
	uint8_t                                               attribute_count = 0;
};

// Everything a graphics pipeline is made of besides the stage modules its ids name. Aligned so
// that rendering.color_formats can be passed to Vulkan.
struct alignas(4) GraphicsPipelineKey {
	// VS, LS or mesh; HS; TES; PS. 0 marks an absent stage.
	std::array<uint64_t, 4>  stage_ids {};
	PipelineRenderingState   rendering;
	PipelineVertexInputState vertex_input;
	PipelineStaticParameters static_params;

	bool operator==(const GraphicsPipelineKey& other) const;
};

#pragma pack(pop)

// Keys are compared and hashed as bytes.
static_assert(std::has_unique_object_representations_v<GraphicsPipelineKey>);

// A compiled stage with what pipeline creation needs from it besides the key.
struct ShaderModule {
	uint64_t                                     id     = 0;
	vk::ShaderModule                             module = nullptr;
	ShaderRecompiler::IR::CompiledShaderInfo     info;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	std::vector<uint32_t>                        function_code;
	// Rectangle-list PS: the parameters it reads.
	std::vector<RectListParameter>               rect_parameters;
	// Indirect mesh draw: a task shader reads the records and launches the groups.
	bool                                         mesh_task = false;
};

// A draw's depth target and its first color_count color targets.
struct DrawTargets {
	RenderDepthInfo depth;
	RenderColorInfo colors[RENDER_COLOR_ATTACHMENTS_MAX];
	uint32_t        color_count = 0;
};

// A draw's topology and shader stages (from PipelineCache::GetGraphicsPrograms).
struct DrawRenderState {
	// Color targets the pixel program writes.
	uint32_t                             mrt_mask = 0;
	vk::PrimitiveTopology                topology = vk::PrimitiveTopology::ePointList;
	bool                                 primitive_restart_enable = false;
	bool                                 ps_active                = false;
	std::array<ShaderVertexInputInfo, 3> vertex_info;
	ShaderPixelInputInfo                 ps_input_info;
	// Input: the user-data slots a GPU-read indirect draw patches.
	ShaderIndirectOffsets                indirect_offsets;
	bool                                 indirect_draw = false;

	[[nodiscard]] std::span<const ShaderVertexInputInfo> VertexStages() const {
		return {vertex_info.data(), vertex_info[1].stage ? 3u : 1u};
	}
};

// Writes the shader store on its own thread, running jobs in the order they were posted.
class ShaderStoreWriter {
public:
	ShaderStoreWriter();
	// Keeps the first `kept` bytes of the store at `path`, or starts it over with `header`.
	void Open(const std::filesystem::path& path, std::span<const uint8_t> header, uint64_t kept);
	// Whether the store is open.
	explicit operator bool() const { return !m_file.IsInvalid(); }
	// Compresses `record` and appends it on the store thread, in call order.
	void Append(std::vector<uint8_t>&& record);
	void Post(Common::UniqueFunction<void>&& job);
	// Runs the queued jobs and stops the thread; jobs posted later never run. Safe to call again.
	void Finish() { m_thread = {}; }

private:
	friend struct PipelineCacheTestAccess;

	Common::File                             m_file;
	std::mutex                               m_mutex;
	std::condition_variable_any              m_ready;
	std::queue<Common::UniqueFunction<void>> m_jobs;
	// Declared last, so it drains the queue and joins before the rest is destroyed.
	std::jthread m_thread;
};

// Runs jobs on a fixed set of threads (KYTY_ASYNC_SHADERS, KYTY_ASYNC_PIPELINES).
class PipelineWorkers {
public:
	explicit PipelineWorkers(uint32_t count, bool background = false);
	// Drops the jobs not started yet and joins the threads.
	~PipelineWorkers();
	KYTY_CLASS_NO_COPY(PipelineWorkers);
	// An urgent job goes before those not started yet.
	void Submit(Common::UniqueFunction<void>&& job, bool urgent = false);

private:
	std::mutex                               m_mutex;
	std::condition_variable_any              m_ready;
	std::deque<Common::UniqueFunction<void>> m_jobs;
	// Declared last, so the threads stop before the queue is destroyed.
	std::vector<std::jthread> m_threads;
};

// Limits the driver compiles of long shaders to those the host has memory for: one takes gigabytes,
// and several at once can leave none for the rest of the system.
class CompileGate {
public:
	// Returns once a compile of so many SPIR-V words may start: no other runs or, unless `alone`,
	// memory is left for it.
	void Enter(size_t words, bool alone);
	void Leave(size_t words, bool alone);

private:
	std::mutex              m_mutex;
	std::condition_variable m_left;
	uint32_t                m_running = 0;
	uint64_t                m_words   = 0; // Of the compiles that run.
	uint32_t                m_alone   = 0; // Compiles that run or wait to run alone.
};

// The owning renderer serializes access, including saves while the GPU is running.
class PipelineCache {
public:
	// Without a shader store path nothing is kept across runs.
	PipelineCache(GraphicContext& graphics, ShaderRecompiler::IR::ImageHeapSource* image_heap,
	              const std::filesystem::path& shader_store = {});
	~PipelineCache();
	KYTY_CLASS_NO_COPY(PipelineCache);
	// Builds only the functions of a call table that lanes call, once the GPU says which.
	void ReportCalls(CommandScheduler& scheduler);
	// Finishes the queued writes and stops the store thread, then writes the driver cache if it
	// changed.
	void Save();

	struct Pipeline {
		vk::PipelineLayout      pipeline_layout       = nullptr;
		vk::Pipeline            pipeline              = nullptr;
		vk::DescriptorSetLayout descriptor_set_layout = nullptr;
		// The push constant range's stages, which every update names.
		vk::ShaderStageFlags    push_stages;
		bool                    uses_push_descriptors = false;
		bool                    uses_image_heap       = false;
	};

	// Reads the shaders and registers bound in `command` into the state's shader stages.
	// `counted`: a guest's occlusion query counts the draw, which then is not left out.
	void GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state,
	                         bool counted = false);
	// Null skips the dispatch.
	const ShaderModule* GetComputeProgram(const HW::ComputeShaderInfo& regs,
	                                      ShaderComputeInputInfo&      input_info);

	Pipeline& GetGraphicsPipeline(const CommandBuffer& command, const DrawRenderState& state,
	                              const DrawTargets& targets);
	// KYTY_ASYNC_PIPELINES=1: null while the pipeline is created on a worker; the caller skips
	// the draw. Otherwise as GetGraphicsPipeline.
	Pipeline* TryGetGraphicsPipeline(const CommandBuffer& command, const DrawRenderState& state,
	                                 const DrawTargets& targets);
	Pipeline& GetComputePipeline(const ShaderComputeInputInfo& input_info);

private:
	friend struct PipelineCacheTestAccess;

	struct PendingShader;
	struct Program {
		std::unique_ptr<ShaderRecompiler::ShaderSource> call_source;
		ShaderRecompiler::IR::ResourcePlan           resource_plan;
		ShaderRecompiler::IR::ResourceSnapshot       resources;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		std::vector<ShaderModule>                    modules;
		bool                                         skip_dispatch = false;
		// For a program with calls: the link of its source the resource plan and modules are of,
		// and its functions' code.
		uint64_t              planned = 0;
		std::vector<uint32_t> planned_code;
		// Programs that call through tables are built on the workers (KYTY_ASYNC_PIPELINES): the
		// job under way, and a later link that has its plan but no module yet. The planned one runs
		// on.
		std::shared_ptr<PendingShader>     call_job;
		std::shared_ptr<PendingShader>     call_next;
		ShaderRecompiler::IR::ResourcePlan next_plan;
		bool                               reported = false; // Its resources did not materialize.
		// The link the driver could not compile, not tried again.
		std::optional<uint64_t> failed;

		[[nodiscard]] std::span<const uint32_t> FunctionCode() const;
		bool RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime);
		template <bool HasCalls>
		ShaderModule* FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
		                         ShaderRecompiler::IR::PushData::Window  push_data);
		// The module of the resources materialized last.
		template <bool HasCalls>
		ShaderModule* MatchModule(ShaderRecompiler::IR::PushData::Window push_data);
	};

	struct ProgramKey {
		ShaderType            stage           = ShaderType::Unknown;
		uint64_t              hash            = 0;
		uint32_t              user_data_count = 0;
		std::vector<uint32_t> static_state;

		bool operator==(const ProgramKey&) const = default;
	};

	// Variants of one source share a bucket; ProgramKey equality compares the state.
	struct ProgramKeyHash {
		std::size_t operator()(const ProgramKey& key) const { return key.hash; }
	};

	struct GraphicsPipelineKeyHash {
		std::size_t operator()(const GraphicsPipelineKey& key) const;
	};

	using ModuleMap = std::unordered_map<uint64_t, const ShaderModule*>;

	GraphicContext&                        m_graphics;
	ShaderRecompiler::IR::ImageHeapSource* m_image_heap;
	std::unordered_map<ProgramKey, Program, ProgramKeyHash> m_program_cache;
	// Modules compiled per stage.
	std::array<uint32_t, static_cast<size_t>(ShaderType::TessellationEvaluation) + 1> m_compiled {};
	ProgramKey                             m_lookup_key;
	vk::PipelineCache             m_driver_cache = nullptr;
	std::filesystem::path         m_driver_cache_path;
	std::chrono::steady_clock::time_point m_next_driver_cache_save;
	bool                          m_driver_cache_dirty = false;
	std::unordered_map<GraphicsPipelineKey, Pipeline, GraphicsPipelineKeyHash> m_graphics_pipelines;
	std::unordered_map<uint64_t, Pipeline>                                     m_compute_pipelines;
	std::unordered_map<uint64_t, ShaderTessellationInputInfo>                  m_tess_layouts;
	// Records everything first created if a shader store is open, and writes the driver cache.
	ShaderStoreWriter m_store;

	template <typename InputInfo>
	const ShaderModule* GetProgram(const ShaderParams& params, InputInfo& input_info,
	                               ShaderRecompiler::IR::PushData::Window& push_data);
	ShaderModule& CompileModule(Program& program, const ProgramKey& key,
	                            ShaderRecompiler::CompileOptions       options,
	                            ShaderRecompiler::TranslateResult      translated,
	                            ShaderRecompiler::IR::PushData::Window push_data);
	// A module's SPIR-V and host module, built without touching the cache (any thread).
	struct ModuleBuild {
		std::vector<uint32_t>                        spirv;
		decltype(ShaderModule::info)                 info;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		std::vector<uint32_t>                        function_code;
		uint64_t                                     id     = 0;
		vk::ShaderModule                             module = nullptr;
	};
	static ModuleBuild BuildModule(
	    GraphicContext& graphics, const ProgramKey& key, ShaderRecompiler::CompileOptions options,
	    ShaderRecompiler::TranslateResult                   translated,
	    const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	    std::span<const uint32_t> function_code, ShaderRecompiler::IR::PushData::Window push_data);
	ShaderModule& InstallModule(Program& program, const ProgramKey& key,
	                            const ShaderRecompiler::CompileOptions& options, ModuleBuild build);

	// KYTY_ASYNC_SHADERS=1: a graphics program missing from the cache is translated and compiled
	// on the workers; its draws are skipped until it is ready (the program, then its module),
	// instead of stalling the GPU thread.
	std::unordered_map<uint64_t, std::shared_ptr<PendingShader>> m_pending_shaders;
	// Whether the draw is not to be skipped: one of its shaders writes memory, or it is counted.
	bool                               DrawWaits();
	std::array<const ShaderParams*, 4> m_draw_stages {};
	std::optional<bool>                m_draw_waits;      // Known once a stage is missing.
	std::unordered_map<uint64_t, bool> m_shaders_writing; // By the shader's hash.
	// Takes a program with calls through the workers: a module it has, or null before the first.
	const ShaderModule* AsyncCallProgram(Program& program, const ShaderParams& params,
	                                     ShaderComputeInputInfo&                 input_info,
	                                     const ShaderRecompiler::CompileOptions& options,
	                                     const ShaderRecompiler::IR::SrtRuntime& runtime,
	                                     ShaderRecompiler::IR::PushData::Window  push_data);
	void                DropCallJob(const PendingShader& job);
	// The functions of the shader last looked up for its first program, for its other ones.
	std::shared_ptr<ShaderRecompiler::CallGroups> m_call_groups;
	// The functions of call tables that lanes call (CallGroups::report), a range per shader.
	static constexpr uint32_t MaxCallReports = 128;
	static constexpr uint64_t CallReportSize =
	    uint64_t {ShaderRecompiler::IR::CallReportWords} * 4u;
	std::unique_ptr<Buffer> m_call_reports;
	uint32_t                m_call_report_count = 0;
	// The program job whose translation the next module job reuses.
	std::shared_ptr<PendingShader> m_reuse_translation;
	template <typename InputInfo>
	bool AsyncShader(const ShaderParams& params, InputInfo& input_info,
	                 const ShaderRecompiler::CompileOptions& options,
	                 const ShaderRecompiler::IR::SrtRuntime& runtime,
	                 ShaderRecompiler::IR::PushData::Window push_data, const ShaderModule** module);
	struct PendingPipeline {
		Pipeline         pipeline;
		std::atomic_bool done {false};
	};
	std::unordered_map<GraphicsPipelineKey, std::shared_ptr<PendingPipeline>,
	                   GraphicsPipelineKeyHash>
	          m_pending_pipelines;
	Pipeline* GetGraphicsPipelineImpl(const CommandBuffer& command, const DrawRenderState& state,
	                                  const DrawTargets& targets, bool async);
	// Null unless an asynchronous mode is on; reset first when the cache is destroyed.
	std::unique_ptr<PipelineWorkers> m_workers;
	// Programs with calls are large: few at once, apart from the others.
	CompileGate                      m_call_gate;
	std::unique_ptr<PipelineWorkers> m_call_workers;
	void InitializeDriverCache();
	// Marks the driver cache changed and, once per interval, has the store thread write it.
	void CheckpointDriverCache();
	void WriteDriverCache() const;

	// pipelineSerialization.cpp
	void WarmUp(const std::filesystem::path& path);
	bool LoadRecord(std::span<const uint8_t>& records);
	void StoreModule(const ProgramKey& key, const Program& program, const ShaderModule& module,
	                 const std::vector<uint32_t>& spirv);
	void StorePipeline(const GraphicsPipelineKey& key);
	void StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout);
	// Every module by id, with id 0 naming an absent stage.
	[[nodiscard]] ModuleMap MapModules() const;
	// False when a stage id of the key is not in `modules`.
	bool CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
	                            const ModuleMap& modules);
};

// The shader store of the running title; empty unless --shader-cache is on in a Release build
// without debug dumps, which change the SPIR-V.
std::filesystem::path ShaderStorePath();
// Host capabilities that change the emitted SPIR-V.
ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics);

// Stages are indexed like GraphicsPipelineKey::stage_ids.
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache);
// Leaves a null pipeline when the driver could not compile the module.
[[nodiscard]] vk::Result CreatePipelineInternal(GraphicContext&          graphics,
                                                PipelineCache::Pipeline& pipeline,
                                                const ShaderModule&      module,
                                                vk::PipelineCache        driver_cache);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_

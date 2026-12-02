#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/file.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineHelpers.h"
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
#include <optional>
#include <queue>
#include <functional>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <vector>

namespace Libs::Graphics {

// Guest memory that a resolution ahead of execution read. The execution thread repeats the reads
// before it uses the resolution: guest memory may have changed in between (operations that
// execute before the draw write it), and ahead of execution GPU-owned bytes cannot be read.
class GuestReadLog {
public:
	void Clear() {
		m_entries.clear();
		m_bytes.clear();
		m_flat_loads.clear();
		m_words.clear();
		m_refresh.clear();
		m_stage       = 0;
		m_plan        = nullptr;
		m_failed      = false;
		m_gpu_written = false;
	}
	// Reads the backing store without faulting. Strict reads are checked the way specialization
	// memory is read (GPU-owned bytes fail), the others as plain loads.
	bool               Read(uint64_t address, void* data, uint64_t size, bool strict);
	// A plain load the SRT walker made for the stage being resolved; flat_slot names the
	// flattened SRT dword that is its only use (NoFlatSlot otherwise), a descriptor word with
	// refreshable bits (DescriptorSlot()) or a bound tested for zero (ZeroTestSlot).
	void               RecordLoad(uint64_t address, uint32_t value, uint32_t flat_slot);
	// All the loads of one walk (see ShaderRecompiler::IR::SrtLoadsRecorder), as RecordLoad()
	// each would record them.
	void               RecordLoads(std::span<const uint64_t> loads);
	void SetStage(uint32_t stage, const ShaderRecompiler::IR::ResourcePlan* plan = nullptr) {
		m_stage = stage;
		m_plan  = plan;
	}
	void               Fail() { m_failed = true; }
	[[nodiscard]] bool Failed() const { return m_failed; }
	// Whether some read may have taken stale bytes of memory the GPU wrote (the backing store
	// gets them only once read back).
	[[nodiscard]] bool MayHaveReadGpuWrites() const { return m_gpu_written; }
	// Execution thread: whether every read still gives the recorded bytes. The loads that only
	// fill flattened SRT dwords are not compared: RefreshFlatLoads() reads them again. Neither are
	// the refreshable bits of descriptor words: RefreshDescriptorWords() writes their new values.
	// A bound tested for zero only has to stay zero or nonzero.
	[[nodiscard]] bool StillValid() const;
	// Whether StillValid() found descriptor bits to refresh.
	[[nodiscard]] bool HasDescriptorRefresh() const { return !m_refresh.empty(); }
	// Execution thread, after StillValid(): writes the refreshable bits that changed (the guest
	// rewrites V# bases and T# statistics fields after it submits the draws) into the stage's
	// buffer or image descriptors, and the whole word into the flattened SRT dword it also fills.
	void RefreshDescriptorWords(std::span<ShaderRecompiler::IR::ResourceSnapshot>          resources,
	                            std::span<const ShaderRecompiler::IR::ResourcePlan* const> plans) const;
	// Execution thread: writes the current value of each such load into its stage's flattened
	// SRT (the guest rewrites constants, such as a camera matrix, after it submits the draws).
	// `gpu_copies`: the dwords whose bytes the GPU wrote are left to a copy on the GPU (see
	// ResourceSnapshot::gpu_flat_loads) instead of being read back.
	void RefreshFlatLoads(std::span<ShaderRecompiler::IR::ResourceSnapshot> resources,
	                      bool gpu_copies = false) const;

	// Native XPR records (RenderExecutor::NativeXpr*) keep a log and compare it word by word.
	// Whether every read is whole dwords (the log's bytes are then words, in read order).
	[[nodiscard]] bool     DwordAligned() const;
	[[nodiscard]] size_t   WordCount() const { return m_bytes.size() / 4u; }
	[[nodiscard]] uint32_t WordAt(size_t index) const;
	void                   SetWord(size_t index, uint32_t value);
	// The same reads at the same addresses, in the same order.
	[[nodiscard]] bool     SameReads(const GuestReadLog& other) const;
	// Execution thread: appends (word index, value now) for every logged word whose value changed,
	// read as StillValid() reads it. False when a read fails (or the log is not DwordAligned()).
	[[nodiscard]] bool     CollectChanges(std::vector<std::pair<uint32_t, uint32_t>>& changed) const;
	// Diagnostics (DSP-INSTR): the first entry StillValid() would refuse.
	[[nodiscard]] bool     FirstMismatch(uint32_t& index, uint64_t& address, uint32_t& size, uint32_t& old_value,
	                                     uint32_t& new_value) const;
	template <typename Function>
	void ForEachRead(Function&& function) const {
		for (const auto& entry: m_entries) {
			function(entry.address, uint64_t {entry.size});
		}
	}

private:
	static constexpr uint64_t StrictCheckBytes = 64;
	struct Entry {
		uint64_t address = 0;
		uint32_t size    = 0;
		uint32_t offset  = 0;
		bool     strict  = false;
		// One dword whose value is only a bound tested for zero (see ZeroTestSlot).
		bool     zero_test = false;
		// A large strict read whose pages were watched: the version of its bytes
		// (LibKernel::Memory::WatchStrictRead()), 0 when they compare whole.
		uint64_t watched = 0;
		// The descriptor words with refreshable bits among its dwords: m_words[words_begin, words_end).
		uint32_t words_begin = 0;
		uint32_t words_end   = 0;
	};
	// A load of one descriptor word with refreshable bits.
	struct Word {
		uint32_t offset = 0; // Of its bytes in m_bytes.
		uint32_t stage  = 0;
		uint32_t source = 0;
		uint32_t word   = 0;
		uint32_t mask   = 0;
	};
	// Reads the entry's bytes now, as StillValid() does.
	void ReadNow(const Entry& entry, uint8_t* bytes) const;
	// Whether the entry's bytes differ from the recorded ones only in refreshable bits.
	[[nodiscard]] bool OnlyRefreshableBitsChanged(const Entry& entry) const;
	// Consecutive dwords of one page that fill consecutive flattened SRT dwords of a stage.
	struct FlatLoad {
		uint64_t address = 0;
		uint32_t stage   = 0;
		uint32_t slot    = 0;
		uint32_t count   = 1;
	};
	void                  Append(uint64_t address, const void* data, uint32_t size, bool strict,
	                             bool zero_test = false);
	// Whether a bound tested for zero is still zero, or still nonzero.
	[[nodiscard]] bool ZeroTestHolds(const Entry& entry) const;
	std::vector<Entry>    m_entries;
	std::vector<uint8_t>  m_bytes;
	std::vector<FlatLoad> m_flat_loads;
	std::vector<Word>     m_words;
	// Entries whose refreshable bits changed (found by StillValid()).
	mutable std::vector<uint32_t> m_refresh;
	// The pages StillValid() found GPU-owned or not, by page % size, for RefreshFlatLoads().
	struct CheckedPage {
		uint64_t       page    = UINT64_MAX;
		bool           owned   = false;
		const uint8_t* backing = nullptr;
	};
	mutable std::array<CheckedPage, 8> m_checked {};
	uint32_t              m_stage       = 0;
	const ShaderRecompiler::IR::ResourcePlan* m_plan = nullptr;
	bool                  m_failed      = false;
	bool                  m_gpu_written = false;
};

// Storage of the shader programs a draw resolved ahead of its execution: the resource snapshots
// and specializations its stages point to, and the guest memory they read.
struct ProgramResolution {
	static constexpr uint32_t MaxStages = 4;

	std::array<ShaderRecompiler::IR::ResourceSnapshot, MaxStages>       resources;
	std::array<ShaderRecompiler::IR::ResourceSpecialization, MaxStages> specializations;
	// The resource plans the stages were resolved with.
	std::array<const ShaderRecompiler::IR::ResourcePlan*, MaxStages>    plans {};
	GuestReadLog                                                        reads;
	uint32_t                                                            stages = 0;
	// Revalidate() refreshed descriptor bits that changed since the resolution read them.
	bool                                                                refreshed_words = false;

	void Reset() {
		reads.Clear();
		stages          = 0;
		refreshed_words = false;
	}
	// Execution thread: whether the resolution holds, with its flattened SRT dwords read again.
	// `gpu_flat_loads`: see GuestReadLog::RefreshFlatLoads().
	[[nodiscard]] bool Revalidate(bool gpu_flat_loads = false) {
		if (!reads.StillValid()) {
			return false;
		}
		refreshed_words = reads.HasDescriptorRefresh();
		reads.RefreshDescriptorWords(std::span(resources).first(stages), std::span(plans).first(stages));
		reads.RefreshFlatLoads(std::span(resources).first(stages), gpu_flat_loads);
		return true;
	}
};

struct GraphicContext;
struct ShaderParams;
struct ManifestModule;
struct PipelineManifest;
class CommandBuffer;

namespace HW {
class Context;
class UserConfig;
class Shader;
} // namespace HW

namespace ShaderRecompiler {
struct CompileOptions;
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
	// VS or LS: the host format of each vertex input attribute.
	std::vector<vk::Format>                      vertex_formats;
	// Rectangle-list PS: the parameters it reads.
	std::vector<RectListParameter>               rect_parameters;
	// Indirect mesh draw: a task shader reads the records and launches the groups.
	bool                                         mesh_task = false;
	// The size of the module's SPIR-V: small pipelines compile at once (GetGraphicsPipeline).
	uint32_t                                     spirv_words = 0;
	// A pixel program instrumented for GET_LOD_STATS: the same program without the recording, for
	// draws in which no image has a mip-statistics counter (DrawRenderState::ps_plain). Its storage
	// buffer atomics alone make the driver run the depth and stencil tests after a shader that can
	// discard.
	std::shared_ptr<const ShaderModule>          plain;
	// A compute program built without native ray tracing while it is on (the guest's walks): the
	// program of a dispatch without a TLAS (see PipelineCache::GetComputeProgram()).
	bool                                         guest_traversal = false;
	// The resource plan of the program the module belongs to (null for table modules, see
	// PipelineCache::GetComputeProgramTable()); it lives as long as the cache.
	const ShaderRecompiler::IR::ResourcePlan*    plan = nullptr;
};

// ShaderModule::plain of `module` from the variant's SPIR-V; null when the module fails.
[[nodiscard]] std::shared_ptr<const ShaderModule> MakePlainModule(const ShaderModule&   module,
                                                                  std::span<const uint32_t> spirv,
                                                                  vk::Device            device);

// Whether every color target the draw writes is at most 1024 pixels wide and
// high (default 1024; 0 = off): glyph atlases and cached UI layers, which a game draws once.
// Such draws are never skipped while their pipeline compiles.
[[nodiscard]] bool SmallColorTargetDraw(const HW::Context& context);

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
	// The pixel program's plain variant replaces it (ShaderModule::plain).
	bool                                 ps_plain                 = false;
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

// What a kind of work took lately (seconds), for the estimates of the pipeline precompilation:
// the mean of the first samples, then a moving average. A few samples are no estimate (the first
// creations also warm up the driver).
class PrecompileMean {
public:
	void Add(double seconds) {
		m_samples++;
		m_mean = m_samples <= Window ? m_mean + (seconds - m_mean) / m_samples
		                             : m_mean + (seconds - m_mean) / Window;
	}
	// 0 until there are enough samples.
	[[nodiscard]] double Get() const { return m_samples >= MinSamples ? m_mean : 0.0; }

private:
	static constexpr uint32_t MinSamples = 8;
	static constexpr uint32_t Window     = 32;
	double                    m_mean     = 0.0;
	uint32_t                  m_samples  = 0;
};

// The owning renderer serializes access, including saves while the GPU is running.
class PipelineCache {
public:
	// Without a shader store path nothing is kept across runs.
	PipelineCache(GraphicContext& graphics, ShaderRecompiler::IR::ImageHeapSource* image_heap,
	              const std::filesystem::path& shader_store = {});
	~PipelineCache();
	KYTY_CLASS_NO_COPY(PipelineCache);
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
		// Its shaders are in the title's order of use (NoteUse()).
		bool                    use_noted             = false;
		// Native XPR variant (RenderExecutor::NativeXpr*): the same shaders with an ordinary
		// descriptor set, the flattened SRT and shader data as dynamic storage buffers.
		bool                    native_bindings       = false;
	};

	// Reads the shaders and registers bound in `command` into the state's shader stages.
	void GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state);
	// The resolve thread: resolves the programs of a draw ahead of its execution, with programs
	// and modules that exist, into `ahead`, reading guest memory through its log. False when the
	// execution thread resolves the draw itself; programs it misses are queued to the workers.
	bool GetGraphicsProgramsAhead(const HW::Context& context, const HW::UserConfig& user_config,
	                              const HW::Shader& shaders, DrawRenderState& state,
	                              ProgramResolution& ahead);
	// Null skips the dispatch.
	const ShaderModule* GetComputeProgram(const HW::ComputeShaderInfo& regs,
	                                      ShaderComputeInputInfo&      input_info);
	// The resolve thread: as GetGraphicsProgramsAhead, for a dispatch; null when the execution
	// thread resolves it itself.
	// Resolution thread: a write of guest memory with known bytes (WRITE_DATA) that an operation
	// it passed makes when it executes. Walks ahead of later operations read its bytes until
	// RetireAheadGuestWrites() learns that the execution thread ran it (`executed`: the last
	// operation it ran).
	static void NoteAheadGuestWrite(uint64_t sequence, uint64_t address,
	                                std::span<const uint32_t> data, bool one_address);
	static void RetireAheadGuestWrites(uint64_t executed);
	// Resolution thread: whether walks ahead read writes NoteAheadGuestWrite() noted. Other
	// threads that resolve ahead have none.
	[[nodiscard]] static bool AheadGuestWritesPending();
	// Resolution thread: counts the buffer ranges resolutions ahead found written, which later
	// walks ahead do not read control flow from (the writer may not have run yet).
	[[nodiscard]] static uint64_t AheadWritesSequence();
	// A helper thread that resolves ahead: its walks read the resolution thread's written ranges as
	// of `sequence` (AheadWritesSequence() when it was handed the draw), or later.
	static void SyncAheadWrites(uint64_t sequence);
	// A thread that resolves ahead (`slot` 0: the resolution thread, 1: its helper) walks the
	// resource plans with scratch of its own, without the program lock: several threads resolve
	// ahead at once. Without it, the program lock is held for the whole resolution.
	static void BeginAheadThread(uint32_t slot);
	const ShaderModule* GetComputeProgramAhead(const HW::ComputeShaderInfo& regs,
	                                           ShaderComputeInputInfo&      input_info,
	                                           ProgramResolution&           ahead);

	// With `allow_async`, a pipeline that does not exist yet is created on a background thread
	// and the lookup returns null until it is there (the draw can be skipped meanwhile);
	// otherwise the lookup creates the pipeline, or waits for a background thread creating it.
	// A native-bindings variant (a table pair's, stored after its draw went the normal way) never
	// waits with `allow_async`: null, and PipelineWaiting() is set once it is there.
	Pipeline* GetGraphicsPipeline(const CommandBuffer& command, const DrawRenderState& state,
	                              const DrawTargets& targets, bool allow_async = false,
	                              bool native_bindings = false);
	Pipeline& GetComputePipeline(const ShaderComputeInputInfo& input_info);
	// A table dispatch's pipeline (RenderExecutor::TableDispatchLearn): the pipeline if it exists or a background
	// thread made it; otherwise null, and a background thread creates it (the normal path dispatches meanwhile).
	// Without background threads, or when one failed to create it, GetComputePipeline().
	Pipeline* TryGetComputePipeline(const ShaderComputeInputInfo& input_info);
	// When the last native-bindings GetGraphicsPipeline() returned null: the completion of that
	// pipeline (chenxiao07's PipelineWaiting).
	[[nodiscard]] const std::shared_ptr<const std::atomic<bool>>& PipelineWaiting() const {
		return m_pipeline_waiting;
	}

	// Table mode (chenxiao07's KytyPS5 fork, RenderExecutor::TableDispatch): a program translated so that it
	// reads its SRT slots and buffers from a block the renderer writes for each dispatch or draw (see
	// ShaderRecompiler::IR::EnterTableMode), for one specialization of its resources. Table programs compile on the
	// workers that compile the others: a lookup that finds none queues it and answers Pending until it is there.
	enum class TableStatus : uint8_t {
		Ready,   // `module` is the table program
		Pending, // being compiled: the caller takes the normal path meanwhile
		Refused, // table mode cannot serve this program, or this specialization: for good
	};
	struct TableProgram {
		const ShaderModule* module = nullptr; // info.table_mode, info.table_plan, specialization
		TableStatus         status = TableStatus::Refused;
		// Refused: why (for the logs).
		const std::string*  refusal = nullptr;
		// Pending: set once the compile is done (chenxiao07's TableWaiting).
		std::shared_ptr<const std::atomic<bool>> waiting;
	};
	// The resource plan and the specialization of a normal program's module (null for a table module), both of
	// which live as long as the cache.
	std::pair<const ShaderRecompiler::IR::ResourcePlan*, const ShaderRecompiler::IR::ResourceSpecialization*>
	ProgramPlanOf(const ShaderModule& module) const;
	// IR::SpecializeDirectResources() under the program lock (the other threads evaluate the same plans): the
	// specialization of descriptors the caller evaluated (a table program's TablePlan lists the words).
	bool SpecializeDirectResources(const ShaderRecompiler::IR::ResourcePlan&     plan,
	                               ShaderRecompiler::IR::ResourceSnapshot&       snapshot,
	                               ShaderRecompiler::IR::ResourceSpecialization& specialization);
	// The table program of a dispatch for `specialization`. Prepares `input_info` as GetComputeProgram() does
	// (thread counts, wave size, LDS); the caller sets input_info.stage to the module and its resources.
	TableProgram GetComputeProgramTable(const HW::ComputeShaderInfo& regs, ShaderComputeInputInfo& input_info,
	                                    const ShaderRecompiler::IR::ResourceSpecialization& specialization);
	// The table program of a draw's stage for `specialization`. `push_data_cursor` is where the stage's shader data
	// starts in the push constants, as the draw's normal lookup gets it (in and out as in GetProgram()).
	TableProgram GetVertexProgramTable(const ShaderParams& params, const ShaderVertexInputInfo& input_info,
	                                   const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                                   uint32_t& push_data_cursor);
	TableProgram GetPixelProgramTable(const ShaderParams& params, const ShaderPixelInputInfo& input_info,
	                                  const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                                  uint32_t& push_data_cursor);

private:
	friend struct PipelineCacheTestAccess;

	struct Program {
		std::unique_ptr<ShaderRecompiler::ShaderSource> call_source;
		ShaderRecompiler::IR::ResourcePlan           resource_plan;
		ShaderRecompiler::IR::ResourceSnapshot       resources;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		// A deque: resolutions ahead of execution keep pointers to modules while new ones are
		// added.
		std::deque<ShaderModule>                     modules;
		bool                                         skip_dispatch = false;
		// The module found last by the execution thread and by the others (all under the
		// program lock): consecutive lookups of a thread mostly repeat it, and a program can
		// have many modules.
		std::array<size_t, 2>                        last_module {SIZE_MAX, SIZE_MAX};

		[[nodiscard]] std::span<const uint32_t> FunctionCode() const;
		bool RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime);
		// Null with `failed` set when the resources cannot be resolved now (see GetProgram()).
		template <bool HasCalls>
		ShaderModule* FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
		                         uint32_t push_data_cursor, bool& failed);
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
	// GetProgram() looks up and compiles compute programs without native ray tracing (for a
	// dispatch without a TLAS, see GetComputeProgram()).
	bool                                   m_guest_traversal = false;
	vk::PipelineCache             m_driver_cache = nullptr;
	std::filesystem::path         m_driver_cache_path;
	// Guards the driver cache state below, which the timer thread also reads.
	std::mutex                    m_driver_cache_mutex;
	std::chrono::steady_clock::time_point m_next_driver_cache_save;
	// When the store thread was last given the driver cache to write.
	std::chrono::steady_clock::time_point m_driver_cache_posted;
	bool                          m_driver_cache_dirty = false;
	std::unordered_map<GraphicsPipelineKey, Pipeline, GraphicsPipelineKeyHash> m_graphics_pipelines;
	// Native XPR variants of graphics pipelines, created on demand (never asynchronously).
	std::unordered_map<GraphicsPipelineKey, Pipeline, GraphicsPipelineKeyHash> m_native_graphics_pipelines;
	std::unordered_map<uint64_t, Pipeline>                                     m_compute_pipelines;
	std::unordered_map<uint64_t, ShaderTessellationInputInfo>                  m_tess_layouts;
	// The pipeline the last lookup found; pipelines are never removed while the cache lives.
	GraphicsPipelineKey m_last_graphics_key {};
	Pipeline*           m_last_graphics_pipeline = nullptr;
	// Draws resolve their programs on the resolve thread and, when a resolution is not usable,
	// on the execution thread, which also resolves dispatches. Compile workers add programs.
	std::atomic_flag m_program_lock;

	// Graphics programs compiled on worker threads: the resolve thread queues the programs and
	// modules its draws miss, so the shaders of a new area compile in parallel instead of one
	// after another on the execution thread. Workers only add programs; the execution thread
	// still resolves every draw itself and compiles what they did not add.
	struct CompileJob;
	static constexpr uint32_t CompileWorkers = 6;
	// Under the program lock: programs a worker is compiling, with their number of jobs.
	std::unordered_map<ProgramKey, uint32_t, ProgramKeyHash> m_in_flight;
	std::mutex                                               m_job_mutex;
	std::condition_variable                                  m_job_available;
	std::deque<std::unique_ptr<CompileJob>>                  m_jobs;
	bool                                                     m_stopping = false;
	std::vector<std::jthread>                                m_workers;

	// Records everything first created if a shader store is open, and writes the driver cache.
	ShaderStoreWriter m_store;
	// Checks every quarter second whether the driver cache is due; stopped by Save().
	std::jthread      m_driver_cache_timer;

	bool ResolveGraphicsPrograms(const HW::Context& context, const HW::UserConfig& user_config,
	                             const HW::Shader& shaders, DrawRenderState& state,
	                             ProgramResolution* ahead);
	template <typename InputInfo>
	const ShaderModule* GetProgram(const ShaderParams& params, InputInfo& input_info,
	                               uint32_t& push_data_cursor);
	template <typename InputInfo>
	const ShaderModule* GetAhead(const ShaderParams& params, InputInfo& input_info,
	                             uint32_t& push_data_cursor, ProgramResolution& ahead);
	ShaderModule& CompileModule(Program& program, const ProgramKey& key,
	                            ShaderRecompiler::CompileOptions  options,
	                            ShaderRecompiler::TranslateResult translated,
	                            uint32_t push_data_cursor, std::span<const uint32_t> code);
	// Compiles a module without touching the cache; `spirv` and `plain_spirv` receive its code and
	// that of its plain variant (empty without one).
	ShaderModule BuildModule(const ProgramKey& key, const ShaderRecompiler::CompileOptions& options,
	                         ShaderRecompiler::TranslateResult                   translated,
	                         const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                         std::span<const uint32_t> function_code, uint32_t push_data_cursor,
	                         std::vector<uint32_t>& spirv, std::vector<uint32_t>& plain_spirv,
	                         std::string* table_refusal = nullptr) const;
	// Under the program lock: counts a module added to `program` and records it in the store and
	// the manifest. `options`, `code` and `push_data_cursor` are those it was compiled with.
	void AddedModule(const ProgramKey& key, const Program& program, const ShaderModule& module,
	                 const std::vector<uint32_t>& spirv, const std::vector<uint32_t>& plain_spirv,
	                 const ShaderRecompiler::CompileOptions& options,
	                 std::span<const uint32_t> code, uint32_t push_data_cursor);
	// Destroys the Vulkan modules of `module` and of its plain variant.
	void DestroyModule(const ShaderModule& module) const;
	void LockPrograms();
	void UnlockPrograms();
	// Under the program lock (resolving ahead): queues the program of `key`, or one of its
	// modules, to the compile workers.
	template <typename InputInfo>
	void QueueCompile(const ProgramKey& key, const ShaderParams& params, const InputInfo& input_info,
	                  uint32_t                                            push_data_cursor,
	                  const ShaderRecompiler::IR::ResourceSpecialization* specialization);
	// Execution thread, under the program lock: waits without the lock until no worker compiles
	// the program of `key`. False when none did.
	bool WaitForCompile(const ProgramKey& key);
	template <typename InputInfo>
	void RunCompileJob(CompileJob& job, InputInfo& input_info);
	void CompileWorker();
	void StopWorkers();

	// Table programs (see GetComputeProgramTable()), by the key of the normal program. Under the program lock.
	struct TableVariant {
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		uint32_t                                     push_data_cursor = 0;
		bool                                         done             = false;
		// Set with `done`, for the pairs that wait for this program without the program lock.
		std::shared_ptr<std::atomic<bool>>           waiting = std::make_shared<std::atomic<bool>>(false);
		std::optional<ShaderModule>                  module; // empty when done and refused
		std::string                                  refusal;
	};
	// Deques: a lookup's pointers stay valid while variants are added.
	std::unordered_map<ProgramKey, std::deque<TableVariant>, ProgramKeyHash> m_table_programs;
	template <typename InputInfo>
	TableProgram GetTableProgram(const ShaderParams& params, const InputInfo& input_info,
	                             const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                             uint32_t push_data_cursor);
	template <typename InputInfo>
	void RunTableJob(CompileJob& job, InputInfo& input_info);

	// Pipelines new to the session, created on background threads instead of stalling the
	// execution thread: graphics pipelines of draws that may be skipped until they are there,
	// and compute pipelines of modules the compile workers compiled ahead of their dispatch.
	// Finished pipelines wait in m_async_ready until a lookup takes them; the pending keys are
	// under m_async_mutex.
	struct AsyncPipelineJob {
		bool                               compute = false;
		bool                               native  = false; // a native-bindings variant (m_async_native)
		GraphicsPipelineKey                key {};
		std::array<const ShaderModule*, 4> stages {};
		const ShaderModule*                module = nullptr;
	};
	std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash> m_async_pending_graphics;
	std::unordered_set<uint64_t>                                     m_async_pending_compute;
	// Keys a background thread failed to create: their draws create them and report the error.
	std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash> m_async_failed_graphics;
	std::unordered_map<GraphicsPipelineKey, Pipeline, GraphicsPipelineKeyHash> m_async_ready;
	// Native-bindings variants a background thread creates or created (under m_async_mutex): the
	// flag is set when the pipeline is in `pipeline` (null handles: the driver refused it, and the
	// next lookup creates it and reports the error).
	struct AsyncNativePipeline {
		std::shared_ptr<std::atomic<bool>> done = std::make_shared<std::atomic<bool>>(false);
		Pipeline                           pipeline;
	};
	std::unordered_map<GraphicsPipelineKey, AsyncNativePipeline, GraphicsPipelineKeyHash> m_async_native;
	std::shared_ptr<const std::atomic<bool>>                                   m_pipeline_waiting;
	std::unordered_map<uint64_t, Pipeline>                                     m_async_ready_compute;
	std::unordered_set<uint64_t>                                               m_async_asked_compute; // (TryGetComputePipeline)
	std::mutex                                                       m_async_mutex;
	std::condition_variable                                          m_async_available;
	std::deque<AsyncPipelineJob>                                     m_async_jobs;
	// Pipelines no draw has asked for (QueueSiblingPipeline()): created once m_async_jobs is empty.
	std::deque<AsyncPipelineJob>                                     m_async_sibling_jobs;
	// Under m_async_mutex, on the thread that draws. A draw has asked for a pipeline whose pixel
	// program has a plain variant (ShaderModule::plain): the same pipeline with the other of the
	// two is queued behind those draws wait for. A game's draws use both, as the textures they
	// sample have a mip statistics counter or not: of the 1158 pipelines of a first session of
	// Demon's Souls, 522 were the other variant of one used before.
	void QueueSiblingPipeline(const GraphicsPipelineKey& key, const std::array<const ShaderModule*, 4>& stages,
	                          const ShaderModule* pixel);
	bool                                                             m_async_stopping = false;
	std::vector<std::jthread>                                        m_async_threads;
	// Lookups take the pipelines background threads created from the m_async_ready maps: with
	// asynchronous pipelines, or while the manifest creates pipelines.
	bool                                                             m_async_handoff = false;
	// While the manifest creates pipelines: every key and compute module id some thread has
	// created or is creating, so that none is created twice (under m_async_mutex).
	std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash> m_claimed_graphics;
	std::unordered_set<uint64_t>                                     m_claimed_compute;

	// pipelinePrecompile.cpp: with helpers and a manifest, when the pipelines the driver has to
	// compile ahead of the game would take long, the game is stopped while they compile (after
	// asking the player, by --pipeline-precompile). And when the game's GPU work waits long for a
	// pipeline, a notice says so.
	std::jthread m_precompile;
	void         StartPrecompile();
	void         Precompile(const std::stop_token& stop);

	// The threads that run the game's GPU work and wait for a pipeline: one the driver creates on
	// them, or one a helper or background thread creates. Not on the path of pipelines found.
	struct PipelineStall {
		uint32_t                              threads = 0;
		// When the first of them began to wait, and when the last one stopped.
		std::chrono::steady_clock::time_point since;
		std::chrono::steady_clock::time_point ended;
	};
	class StallScope {
	public:
		explicit StallScope(PipelineCache& cache);
		~StallScope();
		KYTY_CLASS_NO_COPY(StallScope);

	private:
		PipelineCache& m_cache;
	};
	mutable std::mutex m_stall_mutex;
	PipelineStall      m_stall;
	[[nodiscard]] PipelineStall GetPipelineStall() const;

	// Compute pipelines compiled by helper processes (see PipelineHelpers), with the manifest:
	// those of its modules and those of the modules the compile workers add. A job's ticket is
	// the module id; the helper's pipeline cache data is kept, and written with the driver cache.
	std::unique_ptr<PipelineHelpers> m_helpers;
	// Under m_async_mutex: the jobs of the helpers (also in m_async_pending_compute).
	std::unordered_map<uint64_t, const ShaderModule*> m_helper_jobs;
	// Caches of the helpers' pipelines not written yet, and those written (store thread).
	std::mutex                                        m_helper_caches_mutex;
	std::vector<vk::PipelineCache>                    m_helper_caches;
	vk::PipelineCache                                 m_helper_cache = nullptr;
	std::atomic<uint64_t> m_helper_found {0}, m_helper_created {0}, m_helper_compiled_here {0},
	    m_helper_taken_back {0};
	void StartHelpers();
	void StopHelpers();
	// Creates the compute pipeline of `module` from the driver cache, or has a helper compile it;
	// false, with nothing done, when there are no helpers. The pipeline is claimed and pending.
	bool CreateComputePipelineElsewhere(const ShaderModule& module, const std::vector<uint32_t>& spirv,
	                                    bool urgent);
	void OnHelperResult(PipelineHelpers::Result&& result);
	// Publishes a pipeline a background thread created (m_async_ready_compute).
	void PublishComputePipeline(const ShaderModule& module, const Pipeline& pipeline,
	                            std::chrono::steady_clock::time_point started);

	void QueueAsyncPipeline(const AsyncPipelineJob& job);
	// Under m_async_mutex: removes a queued job no thread has started; false when none matches.
	template <typename Matches>
	bool TakeQueuedAsyncPipeline(Matches&& matches);
	void AsyncPipelineWorker();
	void StopAsyncPipelines();
	// A compile worker added a compute module: its pipeline is created in the background.
	void CreateComputePipelineAhead(const ShaderModule& module, const std::vector<uint32_t>& spirv);
	// Under m_async_mutex: notes that a thread creates the pipeline (see m_claimed_graphics).
	void ClaimPipeline(const GraphicsPipelineKey& key);
	void ClaimComputePipeline(uint64_t module_id);
	void InitializeDriverCache();
	// Marks the driver cache changed and, once per interval, has the store thread write it; sooner
	// after a slow creation.
	void CheckpointDriverCache(bool slow_creation = false);
	// Checkpoints the driver cache after a pipeline whose creation began at `started`.
	void NoteCreatedPipeline(std::chrono::steady_clock::time_point started);
	// Has the store thread write the driver cache if it changed and is due. The caller holds
	// m_driver_cache_mutex.
	void PostDueDriverCache();
	void WriteDriverCache();

	// pipelineSerialization.cpp
	void WarmUp(const std::filesystem::path& path);
	// A record of the store: read from its frame (on any thread), then added to the cache.
	struct StoreRecord;
	bool ReadRecord(std::span<const uint8_t> frame, StoreRecord& record) const;
	// False, with nothing kept of it, for a record the cache cannot take.
	bool AddRecord(StoreRecord& record);
	void StoreModule(const ProgramKey& key, const Program& program, const ShaderModule& module,
	                 const std::vector<uint32_t>& spirv, const std::vector<uint32_t>& plain_spirv);
	void StorePipeline(const GraphicsPipelineKey& key);
	void StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout);
	// Every module by id, with id 0 naming an absent stage.
	[[nodiscard]] ModuleMap MapModules() const;
	// False when a stage id of the key is not in `modules`.
	bool CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
	                            const ModuleMap& modules);

	// Compute programs that no manifest lists read the strides of their buffers at run time
	// (IR::HasRuntimeStride()), so that one module, and one pipeline, serves the buffers of every
	// stride a shader is given: each stride otherwise costs a pipeline the driver compiles on the
	// path of a dispatch. Their modules are recorded as such, and the sessions that list those
	// records build them as they are. The programs listed with their strides keep them compiled
	// in, with the modules they were recorded with. By program hash, fixed once the manifest is
	// open.
	std::unordered_set<uint64_t> m_baked_stride_programs;
	[[nodiscard]] bool RuntimeStride(uint64_t program_hash) const {
		return !m_baked_stride_programs.contains(program_hash);
	}
	// Decides it from the records of the title's manifests. (The records of the programs that
	// read them at run time are given the strides of their modules when they are built.)
	void DecideRuntimeStrides(std::span<PipelineManifest*> manifests);

	// pipelineManifest.cpp: the title's pipeline manifest, loaded at construction. Its modules
	// and pipelines are created on background threads once the guest maps their shaders, and with
	// --record-pipeline-manifest what the session creates is added to it.
	struct ManifestState;
	struct ManifestStateDeleter {
		void operator()(ManifestState* state) const;
	};
	std::unique_ptr<ManifestState, ManifestStateDeleter> m_manifest;
	// Whether background threads create the manifest's modules and pipelines.
	bool                           m_manifest_warm = false;

	void OpenManifest();
	// Stops the manifest's threads and writes a recording.
	void CloseManifest();
	// Under the program lock.
	void RecordModule(const ProgramKey& key, const ShaderRecompiler::CompileOptions& options,
	                  std::span<const uint32_t> code, uint32_t push_data_cursor,
	                  const ShaderModule& module);
	void RecordPipeline(const GraphicsPipelineKey& key);
	void RecordLayout(uint64_t key, const ShaderTessellationInputInfo& layout);
	static void OnShaderMapped(void* userdata, uint64_t hash, std::span<const uint32_t> code);
	// Gives the records that wait for the code of `hash` their code; false when none does.
	// `from_guest`: the guest mapped the shader (the code does not come from the code store or
	// from the game's files).
	bool ProvideCode(uint64_t hash, std::span<const uint32_t> code, bool from_guest);
	// The title's shader code store (<title>_<version>.code next to its recorded manifest): the
	// code of its shaders, kept on this computer. A game maps many of its shaders only when it
	// loads the place that uses them, and until then the manifest cannot build their modules: the
	// thread gives the manifest the code of every listed shader it finds in the store and in the
	// game's files, so that all of the manifest is built from the start (and compiled in one
	// precompilation pause), and then stores what the guest maps.
	void CodeStoreThread(const std::stop_token& stop);
	bool ScanGameFiles(const std::stop_token&                                          stop,
	                   const std::function<void(uint64_t, std::span<const uint32_t>)>& append);
	void ManifestWorker(const std::stop_token& stop);
	// Lists the records of `loaded` that the manifest does not have yet, returning how many modules
	// and pipelines that is, and queues them for the threads.
	std::pair<uint32_t, uint32_t> AddManifestRecords(PipelineManifest& loaded);
	// The shared manifest (what other players recorded) is read again when it changed.
	void ReloadSharedManifest();
	void BuildManifestModule(uint32_t index, std::span<const uint32_t> code,
	                         std::span<const uint32_t> back_code, bool guest_traversal = false);
	void CreateManifestPipeline(uint32_t index);
	// `spirv` is the module's, or empty when another thread compiled it; `from_assets` is the
	// record's (ManifestModule::from_assets).
	void CreateManifestComputePipeline(const ShaderModule& module, const std::vector<uint32_t>& spirv,
	                                   bool from_assets);
	// The stage input of a manifest module with the running host's limits.
	void SetHostInput(ManifestModule& module) const;
	// Under the program lock: the module of `key` that the specialization and push data cursor
	// select, or null.
	const ShaderModule* FindCompiledModule(
	    const ProgramKey& key, const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	    uint32_t push_data_cursor) const;
	void ManifestProgress(bool force);
	void SaveManifestRecording();
	// The manifest's work that is ready to run, for the precompilation's estimates.
	struct ManifestBacklog {
		// Modules whose shaders the guest mapped, not built yet, and the compute ones of them.
		uint32_t modules         = 0;
		uint32_t compute_modules = 0;
		// Graphics pipelines whose modules are built, not created yet.
		uint32_t pipelines       = 0;
		// Records the threads build or create now.
		uint32_t running         = 0;
		// Code of listed shaders still arrives from the code store or the game's files.
		bool     scanning        = false;
		// Modules built, found compiled already, or failed.
		uint64_t modules_done    = 0;
		uint64_t pipelines_done  = 0;
		uint32_t threads         = 0;
		// PrecompileMean of a module build and of a graphics pipeline creation.
		double   module_seconds   = 0.0;
		double   pipeline_seconds = 0.0;
	};
	[[nodiscard]] ManifestBacklog GetManifestBacklog() const;

	// pipelineManifest.cpp: the order in which the title first used its shaders in earlier
	// sessions on this computer (<title>_<version>.use next to its recorded manifest). A title maps
	// far more shaders than it uses soon (Demon's Souls maps thousands while it boots, and its
	// manifest lists them all), and with a cold driver cache the driver takes minutes to compile
	// their pipelines: those the game used before are compiled first, in the order it used them.
	struct UseOrder;
	struct UseOrderDeleter {
		void operator()(UseOrder* order) const;
	};
	std::unique_ptr<UseOrder, UseOrderDeleter> m_use_order;
	void OpenUseOrder(const std::filesystem::path& path);
	// The threads that run the game's GPU work: a pipeline is used for the first time.
	void NoteUse(Pipeline& pipeline, std::span<const ShaderModule* const> stages);
	// The place of a program (by its hash) in the order of use. Of those no earlier session used,
	// the ones the guest has mapped (MappedRank) go before the ones only its files hold
	// (PipelineHelpers::NoRank).
	static constexpr uint32_t MappedRank = PipelineHelpers::NoRank - 1;
	[[nodiscard]] uint32_t    UseRank(uint64_t program_hash) const;
};

// Compute programs compiled with native ray tracing on (see IR::TraceNativeTraversals: the
// compiler rewrites the traversal loops it recognizes) differ from the stored software ones: they
// get their own program keys. `native`: false for the program of a dispatch without
// a TLAS (see PipelineCache::GetComputeProgram()).
void AppendNativeRayTracingKey(ShaderType stage, std::vector<uint32_t>& key, bool native = true);

// The running title's id as cache file names use it; empty when unknown.
std::string PipelineCacheTitleId();
// The shader store of the running title; empty unless --shader-cache is on in a Release build
// without debug dumps, which change the SPIR-V.
std::filesystem::path ShaderStorePath();
// Host capabilities that change the emitted SPIR-V.
ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics);

// Stages are indexed like GraphicsPipelineKey::stage_ids.
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            GraphicsPipelineKey                        key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache);
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, vk::PipelineCache driver_cache);
// Creates the compute pipeline of `module` only when `cache` holds it (without compiling, where
// GraphicContext::pipeline_cache_lookup_enabled); false, with nothing created, otherwise.
bool FindComputePipeline(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                         const ShaderModule& module, vk::PipelineCache cache);
// The pipelines the driver is creating now in this process, on whichever thread (not those the
// helper processes create): how many, how many of them for `slow_seconds` or more, and the time of
// the longest.
struct DriverCreations {
	uint32_t running = 0;
	uint32_t slow    = 0;
	double   longest = 0.0;
};
[[nodiscard]] DriverCreations GetDriverCreations(double slow_seconds);
// Appends "pipeline being created by the driver: <stage> 0x<hash> ...\n" when this thread is inside
// the driver's creation of a guest pipeline, for the report of a host fault in the driver.
void DescribeDriverPipelineCreation(std::string& report);

// A compute module and its SPIR-V for a pipeline helper (PipelineHelpers); the decoded module has
// no Vulkan module yet.
[[nodiscard]] std::vector<uint8_t> EncodeComputeModule(const ShaderModule&          module,
                                                       const std::vector<uint32_t>& spirv);
bool DecodeComputeModule(std::span<const uint8_t> bytes, ShaderModule& module,
                         std::vector<uint32_t>& spirv);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_

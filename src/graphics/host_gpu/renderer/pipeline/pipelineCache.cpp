#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/hostStats.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/blendMapping.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/Tessellation.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/shaderCompiler.h"
#include "kernel/memory.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <spirv-tools/libspirv.hpp>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr auto DriverCacheSaveInterval = std::chrono::minutes {1};

uint8_t RemapSourceAlphaFactor(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Alpha);
		case Prospero::BlendFactor::kOneMinusSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
		default: return factor;
	}
}

vk::PolygonMode ResolvePolygonMode(const HW::ModeControl& mode, bool cull_front, bool cull_back) {
	// PA_SU_SC_MODE_CNTL.POLY_MODE disables both per-face modes when it is zero.
	if (mode.poly_mode == 0) {
		return vk::PolygonMode::eFill;
	}
	EXIT_NOT_IMPLEMENTED(mode.poly_mode != 1);
	if (cull_front && cull_back) {
		return vk::PolygonMode::eFill;
	}
	if (!cull_front && !cull_back && mode.polymode_front_ptype != mode.polymode_back_ptype) {
		EXIT("Pipeline: different polygon modes for two visible faces are unsupported\n");
	}
	// Vulkan has one polygon mode. A culled face does not constrain that mode.
	const auto polygon_mode = cull_front ? mode.polymode_back_ptype : mode.polymode_front_ptype;
	switch (polygon_mode) {
		case 0: return vk::PolygonMode::ePoint;
		case 1: return vk::PolygonMode::eLine;
		case 2: return vk::PolygonMode::eFill;
		default: EXIT("Pipeline: invalid polygon mode %u\n", polygon_mode);
	}
}

std::string DriverCacheSignature(const vk::PhysicalDeviceProperties& properties) {
	constexpr char hex[] = "0123456789abcdef";
	std::string    uuid(VK_UUID_SIZE * 2, '0');
	for (size_t i = 0; i < VK_UUID_SIZE; i++) {
		uuid[i * 2]     = hex[properties.pipelineCacheUUID[i] >> 4u];
		uuid[i * 2 + 1] = hex[properties.pipelineCacheUUID[i] & 0xfu];
	}
	// Driver cache entries already distinguish shader code and pipeline state across builds.
	return fmt::format("KytyPC2:{:08x}:{:08x}:{:08x}:{}\n",
	                   properties.vendorID, properties.deviceID, properties.driverVersion, uuid);
}

std::string PipelineCacheTitleId() {
	std::string title_id;
	if ((!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) &&
	    (!Loader::SystemContentParamSfoGetString("CONTENT_ID", &title_id) || title_id.empty())) {
		return {};
	}
	if (!std::ranges::all_of(title_id, [](unsigned char c) {
		    return std::isalnum(c) != 0 || c == '-' || c == '_';
	    })) {
		return {};
	}
	return title_id;
}

template <typename... Args>
void PipelineCacheLog(fmt::format_string<Args...> format, Args&&... args) {
	auto message = fmt::format(format, std::forward<Args>(args)...);
	message += '\n';
	Log::WriteToConsoleAndLog(message);
}

bool ReadShaderGuestMemory(void*, uint64_t address, std::span<uint32_t> values) {
	// Scalar and unformatted buffer dependencies use the same backing as native raw loads.
	// Image synchronization belongs to formatted buffer bindings, not these reads.
	return !values.empty() &&
	       Libs::LibKernel::Memory::TryReadBufferBacking(address, values.data(), values.size_bytes());
}

void DumpShader(std::span<const uint32_t> words, const std::string& name) {
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	const auto path = Config::GetShaderLogFolder() / name;
	Common::File::CreateDirectories(path.parent_path());
	Common::File file(path);
	if (file.IsInvalid()) {
		const auto path_text = Common::PathToString(path);
		LOGF_COLOR(Log::Color::BrightRed, "Can't create file: %s\n", path_text.c_str());
		return;
	}
	file.Write(words.data(), words.size_bytes());
}

void ValidateShaderSpirv(const char* stage, uint64_t shader_hash,
                         const std::vector<uint32_t>& spirv, bool maintenance8_enabled) {
	if (!Config::ShaderValidationEnabled()) {
		return;
	}
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*,
	                                     const spv_position_t& position, const char* message) {
		messages += fmt::format("{}: {} ({}) {}\n", static_cast<int>(position.line),
		                        static_cast<int>(position.column), static_cast<int>(position.index),
		                        message);
	});
	spvtools::ValidatorOptions validator_options;
	validator_options.SetAllowOffsetTextureOperand(maintenance8_enabled);
	if (tools.Validate(spirv.data(), spirv.size(), validator_options)) {
		return;
	}
	spvtools::SpirvTools disassembler(SPV_ENV_VULKAN_1_2);
	std::string          text;
	disassembler.Disassemble(spirv, &text,
	                         static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_NO_HEADER) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COMMENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_INDENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COLOR));
	LOGF("%s\n", text.c_str());
	EXIT("ShaderRecompiler %s SPIR-V validation failed hash=0x%016" PRIx64 ":\n%s", stage,
	     shader_hash, messages.c_str());
}

} // namespace

ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics) {
	// AMD GPUs (vendor 0x1002) run NMin/NMax as v_min/v_max, which give the guest's NaN and
	// signed-zero results; GLSL.std.450 alone does not order -0 below +0.
	return {.maintenance8           = graphics.maintenance8_enabled,
	        .native_float_min_max   = graphics.physical_device_properties.vendorID == 0x1002u,
	        .device_clock_period_ps = graphics.device_clock_period_ps,
	        .robust_buffer_access   = graphics.robust_buffer_access_enabled,
	        .r8_srgb_views          = graphics.r8_srgb_views,
	        .r8g8_srgb_views        = graphics.r8g8_srgb_views,
	        .relaxed_float          = Config::RelaxedShaderFloatEnabled(),
	        .ray_query              = graphics.ray_query_enabled};
}

std::filesystem::path ShaderStorePath() {
	if (KYTY_BUILD != KYTY_BUILD_RELEASE || !Config::ShaderCacheEnabled() ||
	    Config::GraphicsDebugDumpEnabled()) {
		return {};
	}
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return {};
	}
	return std::filesystem::path("_PipelineCache") / (title_id + ".shaders");
}

bool GraphicsPipelineKey::operator==(const GraphicsPipelineKey& other) const {
	return std::memcmp(this, &other, sizeof(*this)) == 0;
}

std::size_t PipelineCache::GraphicsPipelineKeyHash::operator()(const GraphicsPipelineKey& key) const {
	return XXH3_64bits(&key, sizeof(key));
}

std::span<const uint32_t> PipelineCache::Program::FunctionCode() const {
	return call_source
	    ? std::span<const uint32_t>(call_source->linked->code).subspan(call_source->code.size())
	    : std::span<const uint32_t>{};
}

bool PipelineCache::Program::RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime) {
	const auto revision = call_source->revision;
	ShaderRecompiler::RefreshShaderSource(*call_source, runtime);
	resource_plan.source_reads = call_source->reads;
	return revision != call_source->revision;
}

template <bool HasCalls>
ShaderModule* PipelineCache::Program::FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
                                                 ShaderRecompiler::IR::PushData::Window push_data) {
	EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(resource_plan, runtime, resources,
	                                                    specialization));
	return MatchModule<HasCalls>(push_data);
}

template <bool HasCalls>
ShaderModule*
PipelineCache::Program::MatchModule(ShaderRecompiler::IR::PushData::Window push_data) {
	for (auto& candidate: modules) {
		const auto& layout = candidate.info.bindings;
		if (layout.push_data_start_dword !=
		        push_data.StartFor(layout.ShaderDataDwords(), candidate.info.stage) ||
		    candidate.specialization != specialization) {
			continue;
		}
		if constexpr (HasCalls) {
			if (!std::ranges::equal(candidate.function_code, planned_code)) continue;
		}
		return &candidate;
	}
	return nullptr;
}

ShaderModule& PipelineCache::CompileModule(Program& program, const ProgramKey& key,
                                           ShaderRecompiler::CompileOptions       options,
                                           ShaderRecompiler::TranslateResult      translated,
                                           ShaderRecompiler::IR::PushData::Window push_data) {
	return InstallModule(program, key, options,
	                     BuildModule(m_graphics, key, options, std::move(translated),
	                                 program.specialization, program.FunctionCode(), push_data));
}

PipelineCache::ModuleBuild PipelineCache::BuildModule(
    GraphicContext& graphics, const ProgramKey& key, ShaderRecompiler::CompileOptions options,
    ShaderRecompiler::TranslateResult                   translated,
    const ShaderRecompiler::IR::ResourceSpecialization& specialization,
    std::span<const uint32_t> function_code, ShaderRecompiler::IR::PushData::Window push_data) {
	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::ShadersCompiled,
	                                         Common::DebugCounters::Counter::ShaderCompileNs,
	                                         Common::DebugCounters::Peak::ShaderCompileNs);
	const auto                         profile = SpirvProfile(graphics);
	options.profile    = &profile;
	auto result =
	    ShaderRecompiler::CompileProgram(std::move(translated), options, specialization, push_data);
	ModuleBuild build {
	    .info           = std::move(result.program).TakeCompiledInfo(),
	    .specialization = specialization,
	    .function_code  = {function_code.begin(), function_code.end()},
	};

	// The same inputs give the same module id across runs.
	ShaderRecompiler::IR::Writer inputs;
	ShaderRecompiler::IR::IoAll(inputs, key.stage, key.hash, key.user_data_count, key.static_state,
	                            build.info.bindings.push_data_start_dword, specialization);
	inputs.Raw(function_code.data(), function_code.size_bytes()); // Last, so it needs no size.
	build.id = XXH3_64bits(inputs.bytes.data(), inputs.bytes.size());

	const auto* stage = ShaderRecompiler::StageName(key.stage);
	DumpShader(result.spirv, fmt::format("{}_{:016x}_{:016x}.spv", stage, key.hash, build.id));
	ValidateShaderSpirv(stage, key.hash, result.spirv, profile.maintenance8);
	build.module = CompileSPV(result.spirv, graphics.device);
	build.spirv  = std::move(result.spirv);
	return build;
}

ShaderModule& PipelineCache::InstallModule(Program& program, const ProgramKey& key,
                                           const ShaderRecompiler::CompileOptions& options,
                                           ModuleBuild                             build) {
	// The module keeps the specialization it was built with, which an asynchronous build took
	// from an earlier draw.
	auto& module = program.modules.emplace_back(ShaderModule {
	    .id             = build.id,
	    .module         = build.module,
	    .info           = std::move(build.info),
	    .specialization = std::move(build.specialization),
	    .function_code  = std::move(build.function_code),
	});
	m_compiled[static_cast<size_t>(key.stage)]++;
	// Guest geometry shaders are compiled through the host mesh stage.
	std::printf("Shaders: VS %u | PS %u | CS %u | GS %u | LS %u | HS %u | TES %u\n",
	            m_compiled[static_cast<size_t>(ShaderType::Vertex)],
	            m_compiled[static_cast<size_t>(ShaderType::Pixel)],
	            m_compiled[static_cast<size_t>(ShaderType::Compute)],
	            m_compiled[static_cast<size_t>(ShaderType::Mesh)],
	            m_compiled[static_cast<size_t>(ShaderType::Local)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationControl)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationEvaluation)]);
	// The inputs of these come from the stage's static key.
	if (key.stage == ShaderType::Pixel &&
	    options.input_info.pixel->parameter_mode == ShaderPixelParameterMode::Rectangle) {
		module.rect_parameters = RectListParameters(*options.input_info.pixel, module.info);
	} else if (key.stage == ShaderType::Mesh) {
		module.mesh_task = options.input_info.vertex->indirect_draw;
	}
	// Programs with GPU-selected calls depend on their callees' current code.
	if (program.call_source == nullptr) {
		StoreModule(key, program, module, build.spirv);
	}
	return module;
}

namespace {

bool EnvFlag(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr && *value == '1';
}

bool AsyncShadersEnabled() {
	static const bool enabled = EnvFlag("KYTY_ASYNC_SHADERS");
	return enabled;
}

bool AsyncPipelinesEnabled() {
	static const bool enabled = EnvFlag("KYTY_ASYNC_PIPELINES");
	return enabled;
}

} // namespace

PipelineWorkers::PipelineWorkers(uint32_t count, bool background) {
	m_threads.reserve(count);
	for (uint32_t i = 0; i < count; i++) {
		m_threads.emplace_back([this, background](std::stop_token stop) {
			if (background) Common::Thread::RunInBackground();
			std::unique_lock lock(m_mutex);
			while (m_ready.wait(lock, stop, [this] { return !m_jobs.empty(); })) {
				const auto job = std::move(m_jobs.front());
				m_jobs.pop_front();
				lock.unlock();
				job();
				lock.lock();
			}
		});
	}
}

PipelineWorkers::~PipelineWorkers() {
	{
		std::scoped_lock lock(m_mutex);
		m_jobs.clear();
	}
	for (auto& thread: m_threads) {
		thread.request_stop();
	}
	m_threads.clear();
}

void PipelineWorkers::Submit(Common::UniqueFunction<void>&& job, bool urgent) {
	{
		std::scoped_lock lock(m_mutex);
		if (urgent) {
			m_jobs.push_front(std::move(job));
		} else {
			m_jobs.push_back(std::move(job));
		}
	}
	m_ready.notify_one();
}

void CompileGate::Enter(size_t words, bool alone) {
	// What a compile may take per SPIR-V word (five of 170000 words or so left none of 54 GB, the
	// guest's memory included), and a margin for the rest of the system.
	constexpr uint64_t WordCommit = 32ull << 10u, SystemCommit = 4ull << 30u;
	std::unique_lock   lock(m_mutex);
	if (alone) m_alone++;
	while (m_running != 0) {
		const auto commit = Common::AvailableHostMemory().commit;
		if (m_alone == 0 &&
		    (commit == 0 || commit >= (m_words + words) * WordCommit + SystemCommit))
			break;
		// Memory comes back without notice.
		m_left.wait_for(lock, std::chrono::seconds(1));
	}
	m_running++;
	m_words += words;
}

void CompileGate::Leave(size_t words, bool alone) {
	{
		std::scoped_lock lock(m_mutex);
		m_running--;
		m_words -= words;
		if (alone) m_alone--;
	}
	m_left.notify_all();
}

struct PipelineCache::PendingShader {
	std::atomic_bool done {false};
	bool             new_program = false;
	// Inputs, owned here: the draw that queued the job is gone when it runs.
	std::vector<uint32_t>                        code;
	std::vector<uint32_t>                        back_code;
	std::vector<uint32_t>                        user_data;
	std::vector<uint32_t>                        function_code;
	std::shared_ptr<void>                        input_info;
	ShaderRecompiler::CompileOptions             options;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	ProgramKey                                   key;
	ShaderRecompiler::IR::PushData::Window       push_data;
	// A module job right after its program job: that job's translation, not a second one.
	bool                           pretranslated = false;
	std::shared_ptr<PendingShader> source;
	// For a program with calls: its linked code and which link of its source that is.
	ShaderRecompiler::Decoder::Program decoded;
	uint64_t                           revision = 0;
	// Outputs.
	ShaderRecompiler::TranslateResult translated;
	ModuleBuild                       build;
	Pipeline                          pipeline;
};

// True when the asynchronous path took the request: *module is the module, or null while it is
// built (the draw is skipped). False sends the caller down the synchronous path.
template <typename InputInfo>
bool PipelineCache::AsyncShader(const ShaderParams& params, InputInfo& input_info,
                                const ShaderRecompiler::CompileOptions& options,
                                const ShaderRecompiler::IR::SrtRuntime& runtime,
                                ShaderRecompiler::IR::PushData::Window  push_data,
                                const ShaderModule**                    module) {
	*module                                  = nullptr;
	auto                         entry       = m_program_cache.find(m_lookup_key);
	const bool                   new_program = entry == m_program_cache.end();
	ShaderRecompiler::IR::Writer id;
	ShaderRecompiler::IR::IoAll(id, static_cast<uint32_t>(new_program), m_lookup_key.stage,
	                            m_lookup_key.hash, m_lookup_key.user_data_count,
	                            m_lookup_key.static_state);
	if (!new_program) {
		ShaderRecompiler::IR::IoAll(id, entry->second.specialization, push_data.begin,
		                            push_data.end);
	}
	const auto job_id = XXH3_64bits(id.bytes.data(), id.bytes.size());
	auto       found  = m_pending_shaders.find(job_id);
	if (found == m_pending_shaders.end()) {
		auto job         = std::make_shared<PendingShader>();
		job->new_program = new_program;
		job->key         = m_lookup_key;
		job->code.assign(params.code.begin(), params.code.end());
		job->back_code.assign(options.back_code.begin(), options.back_code.end());
		job->user_data.assign(options.user_data.begin(), options.user_data.end());
		auto info    = std::make_shared<InputInfo>(input_info);
		job->options = options;
		if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
			job->options.input_info.pixel = info.get();
		} else {
			job->options.input_info.vertex = info.get();
		}
		job->input_info        = info;
		job->options.user_data = job->user_data;
		job->options.back_code = job->back_code;
		job->push_data         = push_data;
		if (!new_program) {
			job->specialization      = entry->second.specialization;
			const auto function_code = entry->second.FunctionCode();
			job->function_code.assign(function_code.begin(), function_code.end());
		}
		if (m_reuse_translation != nullptr) {
			job->source        = std::move(m_reuse_translation);
			job->translated    = std::move(job->source->translated);
			job->pretranslated = true;
		}
		m_pending_shaders.emplace(job_id, job);
		m_workers->Submit([job, &graphics = m_graphics] {
			if (!job->pretranslated) {
				job->translated = ShaderRecompiler::TranslateProgram(job->code, job->options);
			}
			if (!job->new_program) {
				job->build =
				    BuildModule(graphics, job->key, job->options, std::move(job->translated),
				                job->specialization, job->function_code, job->push_data);
			}
			job->done.store(true, std::memory_order_release);
		});
		return true;
	}
	auto job = found->second;
	if (!job->done.load(std::memory_order_acquire)) {
		return true;
	}
	m_pending_shaders.erase(found);
	if (job->new_program) {
		entry         = m_program_cache
		                    .emplace(m_lookup_key,
		                             Program {
		                                 .resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(
		                                     job->translated.program),
		                             })
		                    .first;
		auto& program = entry->second;
		EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(
		    program.resource_plan, runtime, program.resources, program.specialization));
		// Its module is the next job, from the same translation.
		m_reuse_translation = job;
		const bool handled  = AsyncShader(params, input_info, options, runtime, push_data, module);
		m_reuse_translation = nullptr;
		return handled;
	}
	auto& installed =
	    InstallModule(entry->second, entry->first, job->options, std::move(job->build));
	input_info.stage = {.module = &installed, .resources = &entry->second.resources};
	*module          = &installed;
	return true;
}

// Whether a shader writes memory: later work (indirect arguments, counters, lists) can read it, so
// its draws are not left out while it is built. Counts any access to GDS.
static bool WritesMemory(std::span<const ShaderRecompiler::Decoder::Instruction> instructions) {
	using Op = ShaderRecompiler::Decoder::Opcode;
	return std::ranges::any_of(instructions, [](const auto& inst) {
		if (inst.gds) return true;
		const auto op     = inst.opcode;
		const auto within = [&](Op first, Op last) { return op >= first && op <= last; };
		return within(Op::BUFFER_STORE_FORMAT_X, Op::BUFFER_STORE_FORMAT_D16_XYZW) ||
		       within(Op::BUFFER_STORE_BYTE, Op::BUFFER_STORE_DWORDX4) ||
		       within(Op::TBUFFER_STORE_FORMAT_X, Op::BUFFER_ATOMIC_FMAX) ||
		       within(Op::FLAT_STORE_BYTE, Op::FLAT_STORE_DWORDX4) ||
		       within(Op::DS_CONSUME, Op::DS_ORDERED_COUNT) ||
		       within(Op::IMAGE_STORE, Op::IMAGE_ATOMIC_FMAX);
	});
}

bool PipelineCache::DrawWaits() {
	if (!m_draw_waits) {
		m_draw_waits = std::ranges::any_of(m_draw_stages, [&](const ShaderParams* stage) {
			if (stage == nullptr) return false;
			const auto [writes, added] = m_shaders_writing.try_emplace(stage->hash, false);
			if (!added) return writes->second;
			namespace Decoder = ShaderRecompiler::Decoder;
			// What a function it calls writes is not known here.
			const auto decoded_writes = [](const Decoder::Program& program) {
				return program.has_swap_pc || WritesMemory(program.instructions);
			};
			const auto writes_whole = [&](std::span<const uint32_t> code) {
				Decoder::Program program;
				Decoder::DecodeProgram(code, program);
				return decoded_writes(program);
			};
			// The first of two merged stages jumps to the second one instead of ending: it comes
			// with its code, or it is the vertex shader before tessellation.
			const bool two   = !stage->back_code.empty();
			const bool local = stage == m_draw_stages[1] && m_draw_stages[2] != nullptr;
			writes->second = two || local ? decoded_writes(Decoder::DecodeFrontProgram(stage->code))
			                              : writes_whole(stage->code);
			writes->second = writes->second || (two && writes_whole(stage->back_code));
			return writes->second;
		});
	}
	return *m_draw_waits;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetProgram(const ShaderParams& params, InputInfo& input_info,
                                              ShaderRecompiler::IR::PushData::Window& push_data) {
	const auto user_data = std::span(params.user_data).first(params.user_data_count);
	ShaderRecompiler::IR::SrtRuntime runtime {
	    .user_data                  = user_data,
	    .shader_base                = params.Base(),
	    .read_specialization_memory = ReadShaderGuestMemory,
	    .image_heap                 = m_image_heap,
	};
	ShaderRecompiler::CompileOptions options {.wave_size = input_info.wave_size};
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		options.stage            = input_info.logical_stage;
		options.input_info.vertex = &input_info;
		options.user_data_base   = 8;
		if (options.stage == ShaderType::Mesh ||
		    options.stage == ShaderType::TessellationControl) {
			options.user_data_base = 0;
		}
		if (options.stage == ShaderType::Mesh) {
			options.wave_size = input_info.mesh.wave_size;
		}
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		options.stage            = ShaderType::Pixel;
		options.input_info.pixel = &input_info;
	} else {
		static_assert(std::is_same_v<InputInfo, ShaderComputeInputInfo>);
		options.stage              = ShaderType::Compute;
		options.input_info.compute = &input_info;
		runtime.workgroup_counts   = input_info.workgroup_counts;
		runtime.indirect_args_address = input_info.indirect_args_address;
		if (input_info.indirect_threads) runtime.indirect_group_size = input_info.threads_num;
	}
	m_lookup_key.stage           = options.stage;
	m_lookup_key.hash            = params.hash;
	m_lookup_key.user_data_count = params.user_data_count;
	BuildStageStaticKey(input_info, m_lookup_key.static_state);
	auto entry = m_program_cache.find(m_lookup_key);
	const auto bind = [&](const ShaderModule& module) {
		input_info.stage = {.module = &module, .resources = &entry->second.resources};
		module.info.bindings.AdvancePushData(push_data, module.info.stage);
		return &module;
	};
	// Which programs of a shader split by its calls to dispatch; whether this one is.
	[[maybe_unused]] const auto grouped = [&](const ShaderRecompiler::ShaderSource& calls) {
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			if (input_info.call_group != 0) return bool {calls.named_groups[input_info.call_group]};
			input_info.call_groups = calls.named_groups;
			input_info.call_report = calls.groups != nullptr ? calls.groups->report_address : 0;
			m_call_groups          = calls.groups;
		}
		return true;
	};
	// A dispatch waits for its program elsewhere: it may run once only.
	[[maybe_unused]] const auto on_workers = [&](const ShaderRecompiler::ShaderSource& calls) {
		return m_call_workers != nullptr && std::ranges::any_of(calls.calls, [](const auto& call) {
			       return call.table.has_value();
		       });
	};
	bool source_changed = false;
	if (entry != m_program_cache.end()) {
		auto& cached = entry->second;
		if (cached.skip_dispatch) return nullptr;
		ShaderModule* module = nullptr;
		if (cached.call_source) {
			source_changed = cached.RefreshCallSource(runtime);
			if (!grouped(*cached.call_source)) return nullptr;
			// Not translated since it was linked, or on the workers (AsyncCallProgram below).
			if (cached.call_job || cached.planned != cached.call_source->revision)
				source_changed = true;
			if (!source_changed) module = cached.FindModule<true>(runtime, push_data);
		} else {
			module = cached.FindModule<false>(runtime, push_data);
		}
		if (module != nullptr) return bind(*module);
	}

	options.shader_hash     = params.hash;
	options.user_data       = user_data;
	options.back_code       = params.back_code;
	options.dump_ir         = Config::GetShaderLogDirection() != Config::LogDirection::Silent;
	options.emit_debug_info = Config::GraphicsDebugDumpEnabled();
	ShaderRecompiler::ShaderSource source;
	// KYTY_ASYNC_SHADERS: a graphics shader without calls is built on the workers.
	[[maybe_unused]] const auto async_result = [&](const ShaderModule* module) {
		if (module == nullptr) {
			input_info.stage = {};
			return module;
		}
		module->info.bindings.AdvancePushData(push_data, module->info.stage);
		return module;
	};
	if constexpr (!std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		// A new program already being built: its source needs no second decoding.
		if (entry == m_program_cache.end() && m_workers != nullptr && AsyncShadersEnabled() &&
		    !m_pending_shaders.empty()) {
			ShaderRecompiler::IR::Writer id;
			ShaderRecompiler::IR::IoAll(id, 1u, m_lookup_key.stage, m_lookup_key.hash,
			                            m_lookup_key.user_data_count, m_lookup_key.static_state);
			if (m_pending_shaders.contains(XXH3_64bits(id.bytes.data(), id.bytes.size())) &&
			    !DrawWaits()) {
				const ShaderModule* module = nullptr;
				AsyncShader(params, input_info, options, runtime, push_data, &module);
				return async_result(module);
			}
		}
	}
	if (entry == m_program_cache.end()) {
		DumpShader(params.code, fmt::format("original/{}_{:016x}.bin",
		                                    ShaderRecompiler::StageName(options.stage), params.hash));
		const auto profile = SpirvProfile(m_graphics);
		options.profile    = &profile;
		source             = ShaderRecompiler::PrepareShaderSource(params.code, options);
		options.profile    = nullptr;
		if (source.unsupported_call_pc != UINT32_MAX) {
			PipelineCacheLog("!!! TEMPORARY COMPUTE DISPATCH SKIP !!! shader=0x{:016x} pc=0x{:08x} "
			                 "reason=unsupported GPU-selected callable target; rendering is incomplete",
			                 params.hash, source.unsupported_call_pc);
			m_program_cache.emplace(m_lookup_key, Program {.skip_dispatch = true});
			return nullptr;
		}
	}
	if constexpr (!std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		const bool no_calls = entry == m_program_cache.end() ? source.calls.empty()
		                                                     : entry->second.call_source == nullptr;
		if (m_workers != nullptr && AsyncShadersEnabled() && no_calls && !source_changed &&
		    !DrawWaits()) {
			const ShaderModule* module = nullptr;
			if (AsyncShader(params, input_info, options, runtime, push_data, &module)) {
				return async_result(module);
			}
		}
	}
	if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		if (entry == m_program_cache.end() && !source.calls.empty()) {
			if (input_info.call_group != 0) {
				source.groups = m_call_groups;
			} else if (source.groups != nullptr && m_call_reports != nullptr) {
				// Shaders past the last report share one: their functions tell them apart.
				const auto offset =
				    uint64_t {m_call_report_count++ % MaxCallReports} * CallReportSize;
				source.groups->report =
				    reinterpret_cast<const uint32_t*>(m_call_reports->Mapped().data() + offset);
				source.groups->report_address = m_call_reports->BufferDeviceAddress() + offset;
			}
			ShaderRecompiler::RefreshShaderSource(source, runtime);
			const bool dispatched = grouped(source);
			if (on_workers(source) || !dispatched) {
				entry = m_program_cache
				            .emplace(
				                m_lookup_key,
				                Program {
				                    .call_source = std::make_unique<ShaderRecompiler::ShaderSource>(
				                        std::move(source)),
				                })
				            .first;
				// Not planned yet: a revision no source has.
				entry->second.planned = UINT64_MAX;
			}
			if (!dispatched) return nullptr;
		}
		if (entry != m_program_cache.end() && entry->second.call_source != nullptr &&
		    on_workers(*entry->second.call_source)) {
			const auto* module =
			    AsyncCallProgram(entry->second, params, input_info, options, runtime, push_data);
			input_info.call_pending = module == nullptr;
			return module != nullptr ? bind(*module) : nullptr;
		}
	}
	auto* current = entry == m_program_cache.end() ? &source : entry->second.call_source.get();
	ShaderRecompiler::TranslateResult translated;
	if (current != nullptr) {
		if (!current->calls.empty()) {
			translated = ShaderRecompiler::TranslateProgram(current->linked->decoded, options);
			translated.program.source_reads = current->reads;
		} else {
			translated = ShaderRecompiler::TranslateProgram(current->decoded, options);
		}
	} else {
		translated = ShaderRecompiler::TranslateProgram(params.code, options);
	}
	if (entry == m_program_cache.end()) {
		auto retained = !source.calls.empty()
		                    ? std::make_unique<ShaderRecompiler::ShaderSource>(std::move(source))
		                    : nullptr;
		entry = m_program_cache.emplace(m_lookup_key, Program {
		    .call_source   = std::move(retained),
		    .resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program),
		}).first;
		auto& program = entry->second;
		if (program.call_source != nullptr) {
			program.planned      = program.call_source->revision;
			const auto functions = program.FunctionCode();
			program.planned_code.assign(functions.begin(), functions.end());
		}
		EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(
		    program.resource_plan, runtime, program.resources, program.specialization));
	} else if (source_changed) {
		entry->second.resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		entry->second.planned       = entry->second.call_source->revision;
		const auto functions        = entry->second.FunctionCode();
		entry->second.planned_code.assign(functions.begin(), functions.end());
		if (const auto* module = entry->second.FindModule<true>(runtime, push_data)) {
			return bind(*module);
		}
	}
	return bind(CompileModule(entry->second, entry->first, options, std::move(translated),
	                          push_data));
}

// Frees what a finished job built that no program takes.
void PipelineCache::DropCallJob(const PendingShader& job) {
	if (!job.done.load(std::memory_order_acquire)) return;
	if (job.pipeline.pipeline) m_graphics.device.destroyPipeline(job.pipeline.pipeline, nullptr);
	if (job.pipeline.pipeline_layout) {
		m_graphics.device.destroyPipelineLayout(job.pipeline.pipeline_layout, nullptr);
		m_graphics.device.destroyDescriptorSetLayout(job.pipeline.descriptor_set_layout, nullptr);
	}
	if (job.build.module) m_graphics.device.destroyShaderModule(job.build.module, nullptr);
}

const ShaderModule*
PipelineCache::AsyncCallProgram(Program& program, const ShaderParams& params,
                                ShaderComputeInputInfo&                 input_info,
                                const ShaderRecompiler::CompileOptions& options,
                                const ShaderRecompiler::IR::SrtRuntime& runtime,
                                ShaderRecompiler::IR::PushData::Window  push_data) {
	auto& source = *program.call_source;
	// The translation a module job takes over.
	std::shared_ptr<PendingShader> translation;
	if (program.call_job && program.call_job->done.load(std::memory_order_acquire)) {
		const auto job = std::exchange(program.call_job, nullptr);
		if (job->new_program) {
			program.next_plan = ShaderRecompiler::IR::ExtractResourcePlan(job->translated.program);
			program.call_next = job;
			translation       = job;
		} else {
			if (program.planned != job->revision) {
				program.resource_plan = std::exchange(program.next_plan, {});
				program.planned       = job->revision;
				program.planned_code  = job->function_code;
				program.call_next     = nullptr;
			}
			if (job->pipeline.pipeline == nullptr) {
				DropCallJob(*job);
				program.failed = job->revision;
				return nullptr;
			}
			const auto& module =
			    InstallModule(program, job->key, job->options, std::move(job->build));
			m_compute_pipelines.try_emplace(module.id, job->pipeline);
			CheckpointDriverCache();
		}
	}
	const ShaderModule* module = nullptr;
	// The table's data may not suit a function yet, or ever: leave the dispatch out until it does.
	const auto materialize = [&](const ShaderRecompiler::IR::ResourcePlan&     plan,
	                             ShaderRecompiler::IR::ResourceSnapshot&       resources,
	                             ShaderRecompiler::IR::ResourceSpecialization& specialization) {
		if (ShaderRecompiler::IR::MaterializeResources(plan, runtime, resources, specialization))
			return true;
		if (!std::exchange(program.reported, true)) {
			PipelineCacheLog("Calls: shader {:016x} group {} is left out: its resources above",
			                 params.hash, source.group);
		}
		return false;
	};
	bool usable = true;
	if (program.planned != UINT64_MAX) {
		program.resource_plan.source_reads = source.reads;
		usable = materialize(program.resource_plan, program.resources, program.specialization);
		if (usable) module = program.MatchModule<true>(push_data);
	}
	if (program.call_job != nullptr || program.failed == source.revision ||
	    ((module != nullptr || !usable) && program.planned == source.revision))
		return module;

	// Next: the link translated last if it has no module yet, then the newest link, and for the
	// planned one a module for the resources it has now.
	auto        job          = std::make_shared<PendingShader>();
	const auto* linked       = program.call_next.get();
	const bool  current_link = linked == nullptr && program.planned == source.revision;
	job->new_program         = linked == nullptr && !current_link;
	job->key                 = m_lookup_key;
	if (linked != nullptr) {
		job->revision      = linked->revision;
		job->code          = linked->code;
		job->decoded       = linked->decoded;
		job->function_code = linked->function_code;
		ShaderRecompiler::IR::ResourceSnapshot resources;
		program.next_plan.source_reads = source.reads;
		if (!materialize(program.next_plan, resources, job->specialization)) return module;
	} else {
		job->revision            = source.revision;
		job->code                = source.linked->code;
		job->decoded             = source.linked->decoded;
		const auto function_code = program.FunctionCode();
		job->function_code.assign(function_code.begin(), function_code.end());
		if (current_link) job->specialization = program.specialization;
	}
	job->decoded.code = job->code;
	job->user_data.assign(options.user_data.begin(), options.user_data.end());
	auto info                       = std::make_shared<ShaderComputeInputInfo>(input_info);
	job->options                    = options;
	job->options.input_info.compute = info.get();
	job->options.user_data          = job->user_data;
	job->options.back_code          = {};
	job->input_info                 = info;
	job->push_data                  = push_data;
	if (translation != nullptr) {
		job->source        = translation; // Its options hold what the translation refers to.
		job->translated    = std::move(translation->translated);
		job->pretranslated = true;
	}
	program.call_job = job;
	// Translations are short and what the next steps wait for; a BVH walk is one shader where the
	// functions of materials are many.
	const bool urgent = job->new_program || program.next_plan.info.ray_query ||
	                    program.resource_plan.info.ray_query;
	m_call_workers->Submit(
	    [job, reads = source.reads, group = source.group, &graphics = m_graphics,
	     cache = m_driver_cache, &gate = m_call_gate] {
		    if (!job->pretranslated) {
			    job->translated = ShaderRecompiler::TranslateProgram(job->decoded, job->options);
			    job->translated.program.source_reads = reads;
		    }
		    if (!job->new_program) {
			    job->build =
			        BuildModule(graphics, job->key, job->options, std::move(job->translated),
			                    job->specialization, job->function_code, job->push_data);
			    const ShaderModule built {
			        .id = job->build.id, .module = job->build.module, .info = job->build.info};
			    auto result = vk::Result::eNotReady;
			    // A driver out of memory fails; the second time nothing else compiles.
			    for (const bool alone: {false, true}) {
				    gate.Enter(job->build.spirv.size(), alone);
				    result = CreatePipelineInternal(graphics, job->pipeline, built, cache);
				    gate.Leave(job->build.spirv.size(), alone);
				    if (result == vk::Result::eSuccess || result == vk::Result::eErrorDeviceLost)
					    break;
				    std::printf(
				        "Calls: shader %016llx group %u failed to compile: %s, %llu MB left\n",
				        static_cast<unsigned long long>(job->key.hash), group,
				        vk::to_string(result).c_str(),
				        static_cast<unsigned long long>(Common::AvailableHostMemory().commit >>
				                                        20u));
				    if (alone) break;
				    graphics.device.destroyPipelineLayout(job->pipeline.pipeline_layout, nullptr);
				    graphics.device.destroyDescriptorSetLayout(job->pipeline.descriptor_set_layout,
				                                               nullptr);
				    job->pipeline = {};
			    }
			    EXIT_NOT_IMPLEMENTED(result == vk::Result::eErrorDeviceLost);
		    }
		    job->done.store(true, std::memory_order_release);
	    },
	    urgent);
	return module;
}

PipelineCache::PipelineCache(GraphicContext&                         graphics,
                             ShaderRecompiler::IR::ImageHeapSource* image_heap,
                             const std::filesystem::path&           shader_store)
    : m_graphics(graphics), m_image_heap(image_heap),
      m_next_driver_cache_save(std::chrono::steady_clock::now() + DriverCacheSaveInterval) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	InitializeDriverCache();
	WarmUp(shader_store);
	if (AsyncShadersEnabled() || AsyncPipelinesEnabled()) {
		constexpr uint32_t threads = 6;
		m_workers                  = std::make_unique<PipelineWorkers>(threads);
		Log::WriteToConsoleAndLog(
		    fmt::format("Pipeline workers: {} threads{}{}\n", threads,
		                AsyncShadersEnabled() ? ", asynchronous graphics shaders" : "",
		                AsyncPipelinesEnabled() ? ", asynchronous graphics pipelines" : ""));
		if (AsyncPipelinesEnabled()) {
			m_call_workers = std::make_unique<PipelineWorkers>(4u, true);
		}
	}
}

void PipelineCache::ReportCalls(CommandScheduler& scheduler) {
	if (m_call_workers == nullptr) return;
	auto reports = std::make_unique<Buffer>(m_graphics, scheduler, MemoryUsage::Download, 0,
	                                        vk::BufferUsageFlagBits::eStorageBuffer |
	                                            vk::BufferUsageFlagBits::eShaderDeviceAddress,
	                                        MaxCallReports * CallReportSize);
	// Read while the GPU writes.
	if (!reports->IsCoherent()) return;
	std::ranges::fill(reports->Mapped(), uint8_t {0});
	m_call_reports = std::move(reports);
}

PipelineCache::~PipelineCache() {
	// Joined workers have finished their jobs; those not started never run.
	m_workers.reset();
	m_call_workers.reset();
	for (auto& program: m_program_cache | std::views::values) {
		if (program.call_job) DropCallJob(*program.call_job);
	}
	for (const auto& job: m_pending_shaders | std::views::values) {
		if (job->done.load(std::memory_order_acquire) && job->build.module) {
			m_graphics.device.destroyShaderModule(job->build.module, nullptr);
		}
	}
	m_pending_shaders.clear();
	m_reuse_translation = nullptr;
	for (auto& [key, job]: m_pending_pipelines) {
		// Handles of a job that never ran are null.
		m_graphics_pipelines.emplace(key, job->pipeline);
	}
	m_pending_pipelines.clear();
	Save();
	auto destroy = [this](const auto& pipelines) {
		for (const auto& pipeline: pipelines | std::views::values) {
			m_graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
			m_graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
			m_graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
		}
	};
	destroy(m_graphics_pipelines);
	destroy(m_compute_pipelines);
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			m_graphics.device.destroyShaderModule(module.module, nullptr);
		}
	}
	m_graphics.device.destroyPipelineCache(m_driver_cache, nullptr);
}

void PipelineCache::InitializeDriverCache() {
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return;
	}
	if (KYTY_BUILD != KYTY_BUILD_RELEASE) {
		PipelineCacheLog("Vulkan pipeline cache: disabled (non-Release build)");
		return;
	}
	m_driver_cache_path     = std::filesystem::path("_PipelineCache") / (title_id + ".bin");
	const auto path         = Common::PathToString(m_driver_cache_path);
	const bool cache_exists = Common::File::IsFileExisting(m_driver_cache_path);
	if (cache_exists) {
		PipelineCacheLog("Vulkan pipeline cache: loading {}", path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initializing {}", path);
	}
	std::vector<uint8_t> initial_data;
	if (cache_exists) {
		Common::File file(m_driver_cache_path, Common::File::Mode::Read);
		const auto   file_size = file.IsInvalid() ? 0 : file.Size();
		const auto   signature = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
		if (file_size >= signature.size() + sizeof(uint64_t) &&
		    file_size <= std::numeric_limits<uint32_t>::max()) {
			std::string cached_signature(signature.size(), '\0');
			uint64_t    payload_hash = 0;
			initial_data.resize(file_size - signature.size() - sizeof(payload_hash));
			uint32_t signature_read = 0;
			uint32_t hash_read      = 0;
			uint32_t payload_read   = 0;
			file.Read(cached_signature.data(), static_cast<uint32_t>(cached_signature.size()),
			          &signature_read);
			file.Read(&payload_hash, sizeof(payload_hash), &hash_read);
			file.Read(initial_data.data(), static_cast<uint32_t>(initial_data.size()),
			          &payload_read);
			file.Close();
			if (signature_read != cached_signature.size() || hash_read != sizeof(payload_hash) ||
			    payload_read != initial_data.size() || cached_signature != signature ||
			    XXH3_64bits(initial_data.data(), initial_data.size()) != payload_hash) {
				initial_data.clear();
				PipelineCacheLog(
				    "Vulkan pipeline cache: invalidating {} (driver or data mismatch)",
				    path);
			}
		} else {
			file.Close();
			PipelineCacheLog("Vulkan pipeline cache: invalidating {} (invalid file size)", path);
		}
	}

	vk::PipelineCacheCreateInfo create {};
	create.initialDataSize = initial_data.size();
	create.pInitialData    = initial_data.empty() ? nullptr : initial_data.data();
	auto result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	if (result != vk::Result::eSuccess && !initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: driver rejected {} ({}); starting empty", path,
		                 vk::to_string(result));
		initial_data.clear();
		create.initialDataSize = 0;
		create.pInitialData    = nullptr;
		result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	}
	if (result != vk::Result::eSuccess) {
		PipelineCacheLog("Vulkan pipeline cache: disabled ({})", vk::to_string(result));
		m_driver_cache = nullptr;
		return;
	}
	if (!initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: loaded {:.2f} MB from {}",
		                 static_cast<double>(initial_data.size()) / 1'000'000.0, path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initialized empty");
	}
}

void PipelineCache::CheckpointDriverCache() {
	if (m_driver_cache == nullptr) {
		return;
	}
	m_driver_cache_dirty = true;
	if (const auto now = std::chrono::steady_clock::now(); now >= m_next_driver_cache_save) {
		m_driver_cache_dirty     = false;
		m_next_driver_cache_save = now + DriverCacheSaveInterval;
		// The cache object is internally synchronized, so pipelines may be created meanwhile.
		m_store.Post([this] { WriteDriverCache(); });
	}
}

void PipelineCache::Save() {
	m_store.Finish();
	if (m_driver_cache_dirty) {
		m_driver_cache_dirty = false;
		WriteDriverCache();
	}
}

void PipelineCache::WriteDriverCache() const {
	size_t               size = 0;
	vk::Result           result;
	std::vector<uint8_t> payload;
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		size   = 0;
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, nullptr);
		if (result != vk::Result::eSuccess || size == 0 ||
		    size > std::numeric_limits<uint32_t>::max()) {
			break;
		}
		payload.resize(size);
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, payload.data());
		if (result != vk::Result::eIncomplete) {
			break;
		}
	}
	if (result != vk::Result::eSuccess || size == 0 ||
	    size > std::numeric_limits<uint32_t>::max()) {
		PipelineCacheLog("Vulkan pipeline cache: save failed ({}, {:.2f} MB)",
		                 vk::to_string(result), static_cast<double>(size) / 1'000'000.0);
		return;
	}
	payload.resize(size);
	auto       prefix       = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
	const auto payload_hash = XXH3_64bits(payload.data(), payload.size());
	prefix.append(reinterpret_cast<const char*>(&payload_hash), sizeof(payload_hash));
	if (!Common::File::CreateDirectories(m_driver_cache_path.parent_path())) {
		PipelineCacheLog("Vulkan pipeline cache: failed to create cache directory");
		return;
	}
	auto temp_path = m_driver_cache_path;
	temp_path += ".tmp";
	Common::File file;
	uint32_t     prefix_written  = 0;
	uint32_t     payload_written = 0;
	if (file.Create(temp_path)) {
		file.Write(prefix.data(), static_cast<uint32_t>(prefix.size()), &prefix_written);
		file.Write(payload.data(), static_cast<uint32_t>(payload.size()), &payload_written);
	}
	const bool flushed = !file.IsInvalid() && file.Flush();
	file.Close();
	const bool written = prefix_written == prefix.size() && payload_written == payload.size() && flushed;
	std::error_code error;
	if (written) {
		std::filesystem::rename(temp_path, m_driver_cache_path, error);
	}
	if (!written || error) {
		PipelineCacheLog("Vulkan pipeline cache: failed to write {}",
		                 Common::PathToString(m_driver_cache_path));
		return;
	}
	PipelineCacheLog("Vulkan pipeline cache: saved {:.2f} MB to {}",
	                 static_cast<double>(payload.size()) / 1'000'000.0,
	                 Common::PathToString(m_driver_cache_path));
}

void PipelineCache::GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state,
                                        bool counted) {
	const auto& context           = command.GetRegisters();
	const auto& user_config       = command.GetUserConfig();
	const auto& sh                = context.GetShaderRegisters();
	const auto& vertex_regs       = command.GetShaders().GetVs();
	const auto& pixel_regs        = command.GetShaders().GetPs();
	auto&       vertex_info       = state.vertex_info;
	auto&       pixel_info        = state.ps_input_info;
	const bool  object_primitive_id = context.HasObjectPrimitiveIdOutput();
	const auto  write_mask          = context.GetRenderTargetMask() & sh.m_cbShaderMask;
	uint32_t    color_output_mask   = object_primitive_id ? 1u << 7u : 0;
	for (uint32_t index = 0; index < RENDER_COLOR_ATTACHMENTS_MAX; index++) {
		const auto slot = ShaderPixelExportTarget(sh.m_cbShaderMask, index);
		if (slot >= RENDER_COLOR_ATTACHMENTS_MAX) {
			break;
		}
		if (sh.target_output_mode[index] != 0 && render_target_mask_slot(write_mask, slot) != 0) {
			color_output_mask |= 1u << slot;
		}
	}
	const auto& db = sh.db_shader_control;
	// Without color outputs, a pixel shader still runs for its depth or coverage side effects.
	const bool pixel_active =
	    pixel_regs.ps_regs.data_addr != 0 &&
	    (color_output_mask != 0 || db.shader_kill_enable || db.shader_z_export_enable ||
	     db.shader_mask_export_enable || db.shader_dual_export_enable ||
	     db.shader_execute_on_noop || sh.AlphaToMask());
	state.ps_active = pixel_active;
	const bool tess_active = user_config.GetPrimType() == Prospero::PrimitiveType::kPatch;
	std::array<ShaderParams, 3> vertex_params;
	if (tess_active) {
		// Guest geometry shaders run as host mesh shaders, which cannot follow tessellation.
		if ((context.GetShaderStages() & 0x20u) != 0) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(
				    "Warning: dropping tessellation draws with a geometry shader.\n");
			}
			return;
		}
		vertex_params = PrepareTessellationPrograms(vertex_regs, context, vertex_info);
		// Reflection decodes both programs; the key also covers the VGT fields in tess.
		const uint64_t layout_key[] = {vertex_params[0].hash, vertex_params[1].hash,
		                               uint64_t {sh.m_vgtLsHsConfig & 0xfff00u} << 32u |
		                                   sh.m_vgtTfParam};
		const auto [layout, inserted] = m_tess_layouts.try_emplace(
		    XXH3_64bits(layout_key, sizeof(layout_key)), vertex_info[0].tess);
		if (inserted) {
			ShaderRecompiler::AnalyzeTessellationPrograms(vertex_params[0].code,
			                                              vertex_params[1].code, layout->second);
			StoreLayout(layout->first, layout->second);
		}
		for (auto& stage: vertex_info) {
			stage.tess = layout->second;
		}
	} else {
		vertex_params[0] = PrepareProgram(vertex_regs, context, user_config, vertex_info[0]);
	}
	const bool mesh_active = vertex_info[0].logical_stage == ShaderType::Mesh;
	if (!tess_active && !mesh_active) {
		vertex_info[0].indirect_offsets = state.indirect_offsets;
		vertex_info[0].indirect_draw    = state.indirect_draw;
	}
	if (object_primitive_id) {
		// PA_CL_OBJPRIM_ID_CNTL = 2: VGT_OBJECT_ID plus the pipelined 32-bit primitive ID.
		EXIT_NOT_IMPLEMENTED(sh.m_paClObjprimIdCntl != 2u || !pixel_active ||
		                     (sh.m_vgtDrawPayloadCntl & 8u) == 0 ||
		                     (!mesh_active && user_config.GetPrimType() != Prospero::PrimitiveType::kTriList));
		const auto& target = context.GetRenderTarget(7);
		EXIT_NOT_IMPLEMENTED(Prospero::ResolveRenderTargetFormat(target.info.format,
		                                                       target.info.channel_type)
		                         .buffer_format != Prospero::BufferFormat::k32UInt);
	}
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(!m_graphics.mesh_shader_enabled);
		auto& mesh              = vertex_info[0].mesh;
		mesh.output_primitive_id = object_primitive_id;
		mesh.host_subgroup_size = m_graphics.subgroup_size;
		const auto& limits      = m_graphics.mesh_shader_properties;
		const auto  logical_threads =
		    mesh.threads_num[0] * mesh.threads_num[1] * mesh.threads_num[2];
		const auto host_threads = ((logical_threads + mesh.wave_size - 1u) / mesh.wave_size) *
		                          std::min(mesh.host_subgroup_size, mesh.wave_size);
		if (host_threads > limits.maxMeshWorkGroupInvocations ||
		    host_threads > limits.maxMeshWorkGroupSize[0] ||
		    mesh.max_vertices > limits.maxMeshOutputVertices ||
		    mesh.max_primitives > limits.maxMeshOutputPrimitives ||
		    mesh.lds_size_dwords * sizeof(uint32_t) > limits.maxMeshSharedMemorySize) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: dropping mesh draws the host does not support (shader 0x{:016x}).\n",
				    vertex_params[0].hash));
			}
			return;
		}
		// A task shader launches each record's groups and passes its draw parameters in a
		// payload beside the LDS, the allocation pair and the Layer array; without room for
		// it, the CPU reads the records.
		if (state.indirect_draw &&
		    (mesh.lds_size_dwords + 2u + mesh.max_vertices +
		     ShaderRecompiler::IR::PushData::MeshTaskPayloadDwordCount) * sizeof(uint32_t) <=
		        limits.maxMeshPayloadAndSharedMemorySize) {
			vertex_info[0].indirect_offsets = state.indirect_offsets;
			vertex_info[0].indirect_draw    = true;
		}
	}
	ShaderParams pixel_params;
	if (pixel_active) {
		std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX>
		    target_export_mapping {};
		for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
			const auto& rt = context.GetRenderTarget(slot);
			if ((color_output_mask & (1u << slot)) != 0 && rt.base.addr != 0) {
				target_export_mapping[slot] =
				    TextureGetRenderTargetFormat(m_graphics, rt.info.format, rt.info.channel_type,
				                                 rt.info.channel_order)
				        .export_mapping;
			}
		}
		pixel_params      = PrepareProgram(pixel_regs, sh, target_export_mapping, pixel_info);
		pixel_info.object_primitive_id = object_primitive_id;
		for (uint32_t export_index = 0; export_index < 8u; export_index++) {
			const auto slot = ShaderPixelExportTarget(pixel_info.target_shader_mask, export_index);
			if (slot >= 8u || pixel_info.target_output_mode[export_index] == 0u) continue;
			const auto& rt = context.GetRenderTarget(slot);
			const auto target_mask = render_target_mask_slot(context.GetRenderTargetMask(), slot);
			if (rt.base.addr == 0 || target_mask == 0u) continue;
			if (rt.info.channel_type == Prospero::ChannelType::kUInt) {
				pixel_info.target_uint_mask |= 1u << export_index;
			} else if (rt.info.channel_type == Prospero::ChannelType::kSInt) {
				pixel_info.target_sint_mask |= 1u << export_index;
			}
			const auto format = Prospero::ResolveRenderTargetFormat(rt.info.format, rt.info.channel_type);
			if (format.buffer_format != Prospero::BufferFormat::k11_11_10UNorm) continue;
			const auto mapping = pixel_info.target_export_mapping[export_index];
			const auto shader_mask = render_target_mask_slot(pixel_info.target_shader_mask, slot);
			const bool blend = context.GetBlendControl(slot).enable && !rt.info.blend_bypass;
			if (blend || (mapping.ApplyMask(target_mask) & 7u) != 7u ||
			    (mapping.ApplyMask(shader_mask) & 7u) != 7u ||
			    pixel_info.target_output_mode[export_index] != 9u) {
				EXIT("unsupported packed UNorm render-target export: slot=%u export=%u mode=%u "
				     "target_mask=0x%x shader_mask=0x%x mapping=0x%02x blend=%u\n",
				     slot, export_index, pixel_info.target_output_mode[export_index], target_mask,
				     shader_mask, mapping.packed, static_cast<uint32_t>(blend));
			}
			pixel_info.target_packed_unorm_mask |= 1u << export_index;
			pixel_info.target_round_mode |= static_cast<uint8_t>(rt.info.round_mode) << export_index;
		}
		if (!mesh_active && !tess_active && Prospero::IsRectList(user_config.GetPrimType())) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::Rectangle;
		} else if (context.GetModeControl().provoking_vtx_last) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::LastVertex;
		} else {
			pixel_info.parameter_mode = ShaderPixelParameterMode::FirstVertex;
		}
		const auto& blend = context.GetBlendControl(0);
		pixel_info.dual_source_blending =
		    blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		    (BlendFactorIsDualSource(blend.color_srcblend) ||
		     BlendFactorIsDualSource(blend.color_destblend) ||
		     (blend.separate_alpha_blend && (BlendFactorIsDualSource(blend.alpha_srcblend) ||
		                                     BlendFactorIsDualSource(blend.alpha_destblend))));
		if (pixel_info.dual_source_blending) {
			// MRT1 supplies the second blend source for target 0; blended targets are not integer.
			pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
			pixel_info.target_export_mapping[1] = pixel_info.target_export_mapping[0];
			pixel_info.target_uint_mask &= ~2u;
			pixel_info.target_sint_mask &= ~2u;
		} else if (blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		           pixel_info.target_output_mode[0] != 0 && pixel_info.target_output_mode[0] != 7 &&
		           std::all_of(std::begin(pixel_info.target_output_mode) + 1,
		                       std::end(pixel_info.target_output_mode),
		                       [](uint8_t mode) { return mode == 0; })) {
			switch (ClassifyBlendMapping(blend, pixel_info.target_export_mapping[0])) {
				case BlendMappingSupport::SourceAlpha:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlpha;
					break;
				case BlendMappingSupport::SourceAlphaOne:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaOne;
					break;
				case BlendMappingSupport::SourceAlphaZero:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaZero;
					break;
				default: break;
			}
			if (pixel_info.alpha_blend_source != ShaderAlphaBlendSource::None) {
				pixel_info.dual_source_blending     = true;
				pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
				pixel_info.target_export_mapping[1] = {};
			}
		}
	}
	auto&       last_stage   = vertex_info[tess_active ? 2u : 0u];
	const auto& clip_control = context.GetClipControl();
	if (clip_control.clip_disable) {
		const auto& viewport = context.GetScreenViewport().viewports[0];
		const auto& limits   = m_graphics.GetPhysicalDeviceProperties().limits;
		auto&       clip     = last_stage.clip_space;
		clip.scale[0]        = viewport.xscale;
		clip.scale[1]        = viewport.yscale;
		clip.offset[0]       = viewport.xoffset;
		clip.offset[1]       = viewport.yoffset;
		clip.half_extent[0] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u)) * 0.5f;
		clip.half_extent[1] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u)) * 0.5f;
		clip.enabled = true;
	} else if (clip_control.user_clip_planes != 0) {
		// CLIP_DISABLE also disables user planes. How they combine with shader clip and cull
		// distances is unverified; draw push constants only reach VS/mesh and PS, and the
		// generated RECTLIST stages do not forward clip distances.
		EXIT_NOT_IMPLEMENTED((last_stage.pa_cl_vs_out_cntl & 0xffffu) != 0 || tess_active ||
		                     Prospero::IsRectList(user_config.GetPrimType()));
		last_stage.user_clip_planes = clip_control.user_clip_planes;
	}
	auto push_data = ShaderRecompiler::IR::PushData::GraphicsWindow(
	    mesh_active, object_primitive_id, last_stage.user_clip_planes);
	m_draw_stages = {pixel_active ? &pixel_params : nullptr, &vertex_params[0],
	                 tess_active ? &vertex_params[1] : nullptr,
	                 tess_active ? &vertex_params[2] : nullptr};
	m_draw_waits  = counted ? std::optional {true} : std::nullopt;
	if (pixel_active) {
		const auto* pixel_program = GetProgram(pixel_params, pixel_info, push_data);
		if (pixel_program == nullptr) {
			// KYTY_ASYNC_SHADERS: still being built; the draw is skipped.
			vertex_info[0].stage = {};
			return;
		}
		const auto& pixel_module = *pixel_program;
		for (const auto& output: pixel_module.info.info.outputs) {
			if (output.kind == ShaderRecompiler::IR::StageOutputKind::Mrt ||
			    output.kind == ShaderRecompiler::IR::StageOutputKind::ObjectPrimitiveId) {
				state.mrt_mask |= 1u << output.location;
			}
		}
		state.mrt_mask &= color_output_mask;
	}
	for (uint32_t i = 0; i < (tess_active ? 3u : 1u); i++) {
		if (GetProgram(vertex_params[i], vertex_info[i], push_data) == nullptr) {
			// KYTY_ASYNC_SHADERS: a stage still being built skips the draw.
			vertex_info[0].stage = {};
			return;
		}
	}
}

const ShaderModule* PipelineCache::GetComputeProgram(const HW::ComputeShaderInfo& regs,
                                                     ShaderComputeInputInfo&      input_info) {
	input_info.host_subgroup_size = m_graphics.SupportsComputeWave64() ? 64u : 32u;
	const auto        params      = PrepareProgram(regs, input_info);
	input_info.lds_storage = input_info.lds_size_dwords * 4u >
	    m_graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize;
	ShaderRecompiler::IR::PushData::Window push_data;
	const auto* module = GetProgram(params, input_info, push_data);
	// HW_ID2 reads are translated with the graphics compute queue's values.
	EXIT_NOT_IMPLEMENTED(module != nullptr && input_info.async_compute &&
	                     module->info.info.reads_queue_id);
	return module;
}

PipelineCache::Pipeline& PipelineCache::GetGraphicsPipeline(const CommandBuffer&   command,
                                                            const DrawRenderState& state,
                                                            const DrawTargets&     targets) {
	return *GetGraphicsPipelineImpl(command, state, targets, false);
}

PipelineCache::Pipeline* PipelineCache::TryGetGraphicsPipeline(const CommandBuffer&   command,
                                                               const DrawRenderState& state,
                                                               const DrawTargets&     targets) {
	return GetGraphicsPipelineImpl(command, state, targets,
	                               m_workers != nullptr && AsyncPipelinesEnabled());
}

PipelineCache::Pipeline* PipelineCache::GetGraphicsPipelineImpl(const CommandBuffer&   command,
                                                                const DrawRenderState& state,
                                                                const DrawTargets&     targets,
                                                                bool                   async) {
	const auto* colors        = targets.colors;
	const auto& depth         = targets.depth;
	const auto  vertex_info   = state.VertexStages();
	const auto& ps_input_info = state.ps_input_info;
	const auto& vs_input_info = vertex_info.front();
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Gfx)", profiler::colors::DeepOrangeA200);

	const bool ps_active    = state.ps_active;
	const bool tessellation = vertex_info.size() == 3;
	std::array<const ShaderModule*, 4> stages {};
	for (uint32_t i = 0; i < vertex_info.size(); i++) {
		stages[i] = vertex_info[i].stage.module;
	}
	if (ps_active) {
		stages[3] = ps_input_info.stage.module;
	}
	const bool mesh        = stages[0]->info.stage == ShaderType::Mesh;
	const auto color_count = targets.color_count;

	auto&             ctx = command.GetRegisters();

	const HW::ModeControl& mc = ctx.GetModeControl();

	GraphicsPipelineKey key {};
	for (uint32_t i = 0; i < stages.size(); i++) {
		if (stages[i] != nullptr) {
			key.stage_ids[i] = stages[i]->id;
		}
	}
	auto&    static_params      = key.static_params;
	auto&    rendering          = key.rendering;
	uint32_t attachment_samples = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		const auto slot = colors[i].target_slot;
		EXIT_IF(slot >= RENDER_COLOR_ATTACHMENTS_MAX);
		rendering.color_count = std::max(rendering.color_count, slot + 1);
		EXIT_IF(!colors[i].image_id || colors[i].desc.view_info.format == vk::Format::eUndefined);
		static_params.color_mask[slot] = colors[i].export_mapping.ApplyMask(
		    render_target_mask_slot(ctx.GetRenderTargetMask(), colors[i].target_slot));
		if (colors[i].desc.info.guest_format == Prospero::BufferFormat::k11_11_10UNorm) {
			static_params.color_mask[slot] = 1u;
		}
		rendering.color_formats[slot] = colors[i].desc.view_info.format;
		if (attachment_samples == 0) {
			attachment_samples = colors[i].desc.info.samples;
		} else if (attachment_samples != colors[i].desc.info.samples) {
			EXIT("mixed color attachment sample counts are unsupported: %u and %u\n",
			     attachment_samples, colors[i].desc.info.samples);
		}
		const auto& rt                        = ctx.GetRenderTarget(colors[i].target_slot);
		const auto& bc                        = ctx.GetBlendControl(colors[i].target_slot);
		auto alpha_source = ShaderAlphaBlendSource::None;
		if (slot == 0 && ps_active) {
			alpha_source = ps_input_info.alpha_blend_source;
		}
		static_params.blend_enable[slot] = bc.enable && !rt.info.blend_bypass;
		if (static_params.blend_enable[slot] && alpha_source == ShaderAlphaBlendSource::None &&
		    ClassifyBlendMapping(bc, colors[i].export_mapping) != BlendMappingSupport::Direct) {
			static_params.blend_enable[slot] = false;
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: blending disabled for unsupported color mapping "
				    "(slot={} mapping=0x{:02x} color={}/{} alpha={}/{} separate={}).\n",
				    slot, colors[i].export_mapping.packed, bc.color_srcblend, bc.color_destblend,
				    bc.alpha_srcblend, bc.alpha_destblend, bc.separate_alpha_blend ? 1 : 0));
			}
		}
		if (static_params.blend_enable[slot]) {
			auto blend = bc;
			switch (alpha_source) {
				case ShaderAlphaBlendSource::SourceAlpha:
					blend.color_srcblend  = RemapSourceAlphaFactor(blend.color_srcblend);
					blend.color_destblend = RemapSourceAlphaFactor(blend.color_destblend);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::SourceAlphaOne:
				case ShaderAlphaBlendSource::SourceAlphaZero:
					// The second source carries the mapped source factor; its alpha stays logical Sa.
					blend.color_srcblend = static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Color);
					blend.color_destblend =
					    static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::None: break;
			}
			static_params.color_srcblend[slot]       = blend.color_srcblend;
			static_params.color_comb_fcn[slot]       = blend.color_comb_fcn;
			static_params.color_destblend[slot]      = blend.color_destblend;
			static_params.separate_alpha_blend[slot] = blend.separate_alpha_blend;
			if (blend.separate_alpha_blend) {
				static_params.alpha_srcblend[slot]  = blend.alpha_srcblend;
				static_params.alpha_comb_fcn[slot]  = blend.alpha_comb_fcn;
				static_params.alpha_destblend[slot] = blend.alpha_destblend;
			}
		}
	}
	const bool with_depth =
	    depth.desc.view_info.format != vk::Format::eUndefined && static_cast<bool>(depth.image_id);
	if (with_depth) {
		const auto aspects       = depth.desc.view_info.aspect;
		rendering.depth_format   = aspects & vk::ImageAspectFlagBits::eDepth
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		rendering.stencil_format = aspects & vk::ImageAspectFlagBits::eStencil
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		if (attachment_samples == 0) {
			attachment_samples = depth.desc.info.samples;
		} else if (attachment_samples != depth.desc.info.samples) {
			EXIT("mixed color/depth sample counts are unsupported: %u and %u\n", attachment_samples,
			     depth.desc.info.samples);
		}
	}
	if (color_count == 0 && !with_depth) {
		attachment_samples = render_sample_count(ctx.GetAaConfig().msaa_num_samples);
		EXIT_IF(!static_cast<bool>(
		    m_graphics.GetPhysicalDeviceProperties().limits.framebufferNoAttachmentsSampleCounts &
		    vulkan_sample_count(attachment_samples)));
	}
	EXIT_IF(attachment_samples == 0 ||
	        vulkan_sample_count(attachment_samples) == vk::SampleCountFlagBits {});

	const auto& clip_control               = ctx.GetClipControl();
	static_params.negative_one_to_one      = !clip_control.dx_clip_space;
	static_params.depth_clip_enable        = clip_control.IsZClipEnabled();
	static_params.topology                 = state.topology;
	static_params.primitive_restart_enable = state.primitive_restart_enable;
	static_params.samples                  = attachment_samples;
	static_params.sample_shading_enable =
	    ps_active && attachment_samples > 1 && ps_input_info.ps_sample_shading;
	static_params.alpha_to_coverage_enable = ps_active && ctx.GetShaderRegisters().AlphaToMask();
	const bool rect_list = Prospero::IsRectList(command.GetUserConfig().GetPrimType());
	static_params.provoking_vtx_last = mc.provoking_vtx_last;
	static_params.polygon_mode =
	    ResolvePolygonMode(mc, !rect_list && mc.cull_front, !rect_list && mc.cull_back);
	if (tessellation) {
		static_params.patch_control_points = vs_input_info.tess.input_control_points;
	} else if (!mesh && static_params.topology == vk::PrimitiveTopology::ePatchList) {
		// Rectangle lists expand through generated tessellation stages.
		static_params.patch_control_points = 3;
	}

	if (!mesh) {
		EXIT_IF(vs_input_info.buffers_num < 0 ||
		        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX ||
		        vs_input_info.resources_num < 0 ||
		        vs_input_info.resources_num > ShaderVertexInputInfo::RES_MAX);
		key.vertex_input.binding_count   = static_cast<uint8_t>(vs_input_info.buffers_num);
		key.vertex_input.attribute_count = static_cast<uint8_t>(vs_input_info.resources_num);
		for (int binding = 0; binding < vs_input_info.buffers_num; binding++) {
			const auto& buffer = vs_input_info.buffers[binding];
			key.vertex_input.bindings[binding] = {.stride   = buffer.stride,
			                                      .instance = buffer.fetch_index != 0};
		}
		for (int attribute = 0; attribute < vs_input_info.resources_num; attribute++) {
			const auto binding = vs_input_info.resources_dst[attribute].buffer_index;
			EXIT_IF(binding < 0 || binding >= vs_input_info.buffers_num);
			key.vertex_input.attributes[attribute] = {
			    .offset = static_cast<uint32_t>(vs_input_info.resources[attribute].Base48() -
			                                    vs_input_info.buffers[binding].addr),
			    .binding = static_cast<uint8_t>(binding),
			    .format  = vs_input_info.resources[attribute].RawFormat(),
			};
		}
	}

	if (const auto found = m_graphics_pipelines.find(key); found != m_graphics_pipelines.end()) {
		return &found->second;
	}
	if (const auto pending = m_pending_pipelines.find(key); pending != m_pending_pipelines.end()) {
		const auto job = pending->second;
		if (async && !job->done.load(std::memory_order_acquire)) {
			return nullptr;
		}
		while (!job->done.load(std::memory_order_acquire)) {
			std::this_thread::sleep_for(std::chrono::microseconds(100));
		}
		m_pending_pipelines.erase(pending);
		auto& ready = m_graphics_pipelines.emplace(key, job->pipeline).first->second;
		StorePipeline(key);
		CheckpointDriverCache();
		return &ready;
	}
	if (async) {
		auto job = std::make_shared<PendingPipeline>();
		m_pending_pipelines.emplace(key, job);
		// Later compilations grow Program::modules: the worker gets copies, not pointers into it.
		auto copies = std::make_shared<std::array<std::optional<ShaderModule>, 4>>();
		for (size_t i = 0; i < stages.size(); i++) {
			if (stages[i] != nullptr) {
				(*copies)[i].emplace(*stages[i]);
			}
		}
		m_workers->Submit([this, job, key, copies] {
			std::array<const ShaderModule*, 4> copied {};
			for (size_t i = 0; i < copied.size(); i++) {
				copied[i] = (*copies)[i] ? &*(*copies)[i] : nullptr;
			}
			Common::DebugCounters::ScopedTimer timer(
			    Common::DebugCounters::Counter::PipelinesCreated,
			    Common::DebugCounters::Counter::PipelineCreateNs,
			    Common::DebugCounters::Peak::PipelineCreateNs);
			CreatePipelineInternal(m_graphics, job->pipeline, key, copied, m_driver_cache);
			job->done.store(true, std::memory_order_release);
		});
		return nullptr;
	}
	auto& pipeline = m_graphics_pipelines.try_emplace(key).first->second;

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(vs_input_info);
		if (ps_active) {
			ShaderDbgDumpInputInfo(ps_input_info);
		}
	}

	{
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_cache);
	}
	StorePipeline(key);
	CheckpointDriverCache();

	return &pipeline;
}

PipelineCache::Pipeline& PipelineCache::GetComputePipeline(const ShaderComputeInputInfo& input_info) {
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Compute)", profiler::colors::RedA100);

	const auto& module = *input_info.stage.module;

	auto [iter, inserted] = m_compute_pipelines.try_emplace(module.id);
	auto& pipeline        = iter->second;
	if (!inserted) {
		return pipeline;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(input_info);
	}

	{
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		EXIT_NOT_IMPLEMENTED(CreatePipelineInternal(m_graphics, pipeline, module, m_driver_cache) !=
		                     vk::Result::eSuccess);
	}
	CheckpointDriverCache();

	return pipeline;
}
} // namespace Libs::Graphics

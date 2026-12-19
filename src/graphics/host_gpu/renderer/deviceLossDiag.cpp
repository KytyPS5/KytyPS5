#include "graphics/host_gpu/renderer/deviceLossDiag.h"

#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/hostMemory.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstring>
#include <fmt/format.h>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics::DeviceLossDiag {

namespace {

constexpr uint32_t RingSize       = 1u << 16u;
constexpr uint32_t ContextEntries = 24;
constexpr size_t   SavedShaders   = 8;
constexpr uint64_t CheckpointEnd  = 1;

struct Entry {
	uint32_t     id   = 0;
	Kind         kind = Kind::Draw;
	ShaderHashes hashes {};
	uint64_t     tick = 0;
	const char*  site = nullptr;
};

GraphicContext*             g_graphics = nullptr;
bool                        g_enabled  = false;
std::array<Entry, RingSize> g_ring;
std::mutex                  g_ring_mutex;
std::atomic<uint32_t>       g_next_id {0};
std::mutex                  g_report_mutex;
bool                        g_reported      = false;
vk::Buffer                  g_marker_buffer = nullptr;
vk::DeviceMemory            g_marker_memory = nullptr;
volatile uint32_t*          g_markers       = nullptr;

constexpr vk::DeviceSize StartedOffset  = 0;
constexpr vk::DeviceSize FinishedOffset = 4;

const char* KindName(Kind kind) {
	switch (kind) {
		case Kind::Draw: return "draw";
		case Kind::DrawIndirect: return "draw-indirect";
		case Kind::Mesh: return "mesh";
		case Kind::Dispatch: return "dispatch";
		case Kind::DispatchIndirect: return "dispatch-indirect";
		case Kind::Internal: return "kyty-internal";
	}
	return "?";
}

void Write(const std::string& text) {
	Log::WriteToConsoleAndLog(text);
}

std::optional<Entry> Find(uint32_t id) {
	const std::scoped_lock lock(g_ring_mutex);
	const auto&            e = g_ring[id % RingSize];
	return id != 0 && e.id == id ? std::optional(e) : std::nullopt;
}

std::string Describe(uint32_t id) {
	if (id == 0) {
		return "none";
	}
	const auto e = Find(id);
	if (!e) {
		return fmt::format("#{} (overwritten)", id);
	}
	if (e->kind == Kind::Internal) {
		return fmt::format("#{} {} site={}", id, KindName(e->kind),
		                   e->site != nullptr ? e->site : "?");
	}
	auto text = fmt::format("#{} {} tick={}", id, KindName(e->kind), e->tick);
	for (const auto hash: e->hashes) {
		if (hash != 0) {
			text += fmt::format(" 0x{:016x}", hash);
		}
	}
	return text;
}

void CreateMarkerBuffer(GraphicContext& graphics) {
	vk::BufferCreateInfo info {};
	info.size        = 64;
	info.usage       = vk::BufferUsageFlagBits::eTransferDst;
	info.sharingMode = vk::SharingMode::eExclusive;
	if (graphics.device.createBuffer(&info, nullptr, &g_marker_buffer) != vk::Result::eSuccess) {
		g_marker_buffer = nullptr;
		return;
	}
	vk::MemoryRequirements requirements {};
	graphics.device.getBufferMemoryRequirements(g_marker_buffer, &requirements);
	vk::PhysicalDeviceMemoryProperties memory {};
	graphics.physical_device.getMemoryProperties(&memory);
	const auto wanted =
	    vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
	uint32_t type = UINT32_MAX;
	for (uint32_t i = 0; i < memory.memoryTypeCount; i++) {
		if ((requirements.memoryTypeBits & (1u << i)) != 0 &&
		    (memory.memoryTypes[i].propertyFlags & wanted) == wanted) {
			type = i;
			break;
		}
	}
	vk::MemoryAllocateInfo allocate {};
	allocate.allocationSize  = requirements.size;
	allocate.memoryTypeIndex = type;
	void* mapped             = nullptr;
	if (type == UINT32_MAX ||
	    graphics.device.allocateMemory(&allocate, nullptr, &g_marker_memory) !=
	        vk::Result::eSuccess ||
	    graphics.device.bindBufferMemory(g_marker_buffer, g_marker_memory, 0) !=
	        vk::Result::eSuccess ||
	    graphics.device.mapMemory(g_marker_memory, 0, VK_WHOLE_SIZE, {}, &mapped) !=
	        vk::Result::eSuccess) {
		graphics.device.destroyBuffer(g_marker_buffer, nullptr);
		g_marker_buffer = nullptr;
		if (g_marker_memory != nullptr) {
			graphics.device.freeMemory(g_marker_memory, nullptr);
			g_marker_memory = nullptr;
		}
		return;
	}
	g_markers    = static_cast<volatile uint32_t*>(mapped);
	g_markers[0] = 0;
	g_markers[1] = 0;
}

void ReportFault() {
	if (!g_graphics->device_fault_enabled) {
		Write("[DEVLOST] VK_EXT_device_fault: not available on this device/driver\n");
		return;
	}
	vk::DeviceFaultCountsEXT counts {};
	auto                     result = g_graphics->device.getFaultInfoEXT(&counts, nullptr);
	if (result != vk::Result::eSuccess && result != vk::Result::eIncomplete) {
		Write(
		    fmt::format("[DEVLOST] vkGetDeviceFaultInfoEXT(counts): {}\n", vk::to_string(result)));
		return;
	}
	std::vector<vk::DeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
	std::vector<vk::DeviceFaultVendorInfoEXT>  vendors(counts.vendorInfoCount);
	counts.vendorBinarySize = 0;
	vk::DeviceFaultInfoEXT info {};
	info.pAddressInfos = addresses.empty() ? nullptr : addresses.data();
	info.pVendorInfos  = vendors.empty() ? nullptr : vendors.data();
	result             = g_graphics->device.getFaultInfoEXT(&counts, &info);
	if (result != vk::Result::eSuccess && result != vk::Result::eIncomplete) {
		Write(fmt::format("[DEVLOST] vkGetDeviceFaultInfoEXT(info): {}\n", vk::to_string(result)));
		return;
	}
	Write(fmt::format("[DEVLOST] device fault: \"{}\" addresses={} vendor_infos={}\n",
	                  info.description.data(), counts.addressInfoCount, counts.vendorInfoCount));
	for (uint32_t i = 0; i < counts.addressInfoCount; i++) {
		const auto& a = addresses[i];
		Write(fmt::format("[DEVLOST]   address[{}] {} reported=0x{:016x} precision=0x{:x}\n", i,
		                  vk::to_string(a.addressType), a.reportedAddress, a.addressPrecision));
	}
	for (uint32_t i = 0; i < counts.vendorInfoCount; i++) {
		const auto& v = vendors[i];
		Write(fmt::format("[DEVLOST]   vendor[{}] \"{}\" code=0x{:016x} data=0x{:016x}\n", i,
		                  v.description.data(), v.vendorFaultCode, v.vendorFaultData));
	}
}

Progress ReportNvCheckpoints() {
	uint32_t count = 0;
	g_graphics->queue.getCheckpointDataNV(&count, nullptr);
	std::vector<vk::CheckpointDataNV> data(count);
	g_graphics->queue.getCheckpointDataNV(&count, data.data());
	Write(fmt::format("[DEVLOST] NV checkpoints: {}\n", count));
	for (uint32_t i = 0; i < count; i++) {
		const auto marker = reinterpret_cast<uintptr_t>(data[i].pCheckpointMarker);
		const auto id     = static_cast<uint32_t>(marker >> 1u);
		Write(fmt::format("[DEVLOST]   stage {} reached {} of {}\n", vk::to_string(data[i].stage),
		                  (marker & CheckpointEnd) != 0 ? "END" : "BEGIN", Describe(id)));
	}
	return CheckpointProgress(data);
}

} // namespace

std::vector<uint32_t> ReadShaderCode(const ShaderCodeRange& range) {
	std::vector<uint32_t> words(range.size_bytes / sizeof(uint32_t));
	if (words.empty() ||
	    LibKernel::Memory::TryReadBacking(range.addr, words.data(), range.size_bytes)) {
		return words;
	}
	uint64_t   readable_size = 0;
	const bool in_module_image =
	    HostMemoryQueryReadable(range.addr, range.size_bytes, readable_size) &&
	    readable_size == range.size_bytes;
	if (!in_module_image) {
		return {};
	}
	std::memcpy(words.data(), reinterpret_cast<const void*>(range.addr),
	            words.size() * sizeof(uint32_t));
	return words;
}

namespace {

void SaveShader(uint64_t hash) {
	if (hash == 0) {
		return;
	}
	const auto ranges = ShaderFindCode(hash);
	if (ranges.empty()) {
		Write(fmt::format("[DEVLOST] shader 0x{:016x}: not in the shader map\n", hash));
		return;
	}
	for (size_t i = 0; i < ranges.size(); i++) {
		const auto& range = ranges[i];
		const auto  words = ReadShaderCode(range);
		if (words.empty()) {
			Write(
			    fmt::format("[DEVLOST] shader 0x{:016x}: guest code at 0x{:016x} is not readable\n",
			                hash, range.addr));
			continue;
		}
		if (XXH3_64bits(words.data(), range.size_bytes) != range.hash) {
			Write(
			    fmt::format("[DEVLOST] shader 0x{:016x}: the guest code at 0x{:016x} changed after "
			                "the command was recorded\n",
			                hash, range.addr));
			continue;
		}
		const auto name = ranges.size() == 1
		                      ? fmt::format("{:016x}.bin", hash)
		                      : fmt::format("{:016x}_{}.bin", hash, i == 0 ? "front" : "back");
		const auto path = Config::GetShaderLogFolder() / "device_lost" / name;
		Common::File::CreateDirectories(path.parent_path());
		Common::File file(path);
		const auto   path_text = Common::PathToString(path);
		if (file.IsInvalid()) {
			Write(fmt::format("[DEVLOST] shader 0x{:016x}: can't create {}\n", hash, path_text));
			continue;
		}
		uint32_t written = 0;
		file.Write(words.data(), range.size_bytes, &written);
		if (written != range.size_bytes) {
			Write(fmt::format("[DEVLOST] shader 0x{:016x}: only {} of {} bytes written to {}\n",
			                  hash, written, range.size_bytes, path_text));
			continue;
		}
		Write(
		    fmt::format("[DEVLOST] shader 0x{:016x}: {} bytes of guest code at 0x{:016x} saved to "
		                "{}\n",
		                hash, range.size_bytes, range.addr, path_text));
	}
}

void SaveUnfinishedShaders(uint32_t from, uint32_t to) {
	std::vector<uint64_t> saved;
	for (uint32_t id = from; id <= to && id != 0; id++) {
		const auto e = Find(id);
		if (!e) {
			continue;
		}
		for (const auto hash: e->hashes) {
			if (hash == 0 || std::ranges::find(saved, hash) != saved.end()) {
				continue;
			}
			if (saved.size() == SavedShaders) {
				return;
			}
			saved.push_back(hash);
			SaveShader(hash);
		}
	}
}

} // namespace

Progress CheckpointProgress(std::span<const vk::CheckpointDataNV> checkpoints) {
	Progress progress;
	for (const auto& checkpoint: checkpoints) {
		const auto marker = reinterpret_cast<uintptr_t>(checkpoint.pCheckpointMarker);
		const auto id     = static_cast<uint32_t>(marker >> 1u);
		if (id == 0) {
			continue;
		}
		progress.started = std::max(progress.started, id);
		if (checkpoint.stage == vk::PipelineStageFlagBits::eBottomOfPipe) {
			progress.finished =
			    std::max(progress.finished, (marker & CheckpointEnd) != 0 ? id : id - 1);
		}
	}
	return progress;
}

void Init(GraphicContext& graphics) {
	g_graphics = &graphics;
	g_enabled  = Config::DeviceLossReportEnabled();
	SetDeviceLostHandler(Report);
	if (!g_enabled) {
		return;
	}
	if (graphics.amd_buffer_marker_enabled) {
		CreateMarkerBuffer(graphics);
	}
	Write(fmt::format("[DEVLOST] device-loss report: device_fault={} nv_checkpoints={} "
	                  "amd_buffer_marker={}\n",
	                  graphics.device_fault_enabled, graphics.nv_checkpoints_enabled,
	                  g_markers != nullptr));
}

void Shutdown() {
	const std::scoped_lock lock(g_report_mutex);
	SetDeviceLostHandler(nullptr);
	if (g_marker_buffer != nullptr) {
		g_graphics->device.destroyBuffer(g_marker_buffer, nullptr);
		g_graphics->device.freeMemory(g_marker_memory, nullptr);
	}
	g_marker_buffer = nullptr;
	g_marker_memory = nullptr;
	g_markers       = nullptr;
	g_enabled       = false;
	g_graphics      = nullptr;
}

static uint32_t Record(vk::CommandBuffer buffer, Kind kind, ShaderHashes hashes, uint64_t tick,
                       const char* site) {
	if (!g_enabled) {
		return 0;
	}
	uint32_t id = g_next_id.fetch_add(1, std::memory_order_relaxed) + 1;
	if (id == 0) {
		id = g_next_id.fetch_add(1, std::memory_order_relaxed) + 1;
	}
	{
		const std::scoped_lock lock(g_ring_mutex);
		g_ring[id % RingSize] = {id, kind, hashes, tick, site};
	}
	if (g_graphics->nv_checkpoints_enabled) {
		buffer.setCheckpointNV(reinterpret_cast<const void*>(static_cast<uintptr_t>(id) << 1u));
	}
	if (g_markers != nullptr) {
		buffer.writeBufferMarkerAMD(vk::PipelineStageFlagBits::eTopOfPipe, g_marker_buffer,
		                            StartedOffset, id);
	}
	return id;
}

uint32_t Begin(vk::CommandBuffer buffer, Kind kind, ShaderHashes hashes, uint64_t tick) {
	return Record(buffer, kind, hashes, tick, nullptr);
}

uint32_t BeginInternal(vk::CommandBuffer buffer, const char* site) {
	return Record(buffer, Kind::Internal, {}, 0, site);
}

void End(vk::CommandBuffer buffer, uint32_t id) {
	if (!g_enabled || id == 0) {
		return;
	}
	if (g_graphics->nv_checkpoints_enabled) {
		buffer.setCheckpointNV(
		    reinterpret_cast<const void*>((static_cast<uintptr_t>(id) << 1u) | CheckpointEnd));
	}
	if (g_markers != nullptr) {
		buffer.writeBufferMarkerAMD(vk::PipelineStageFlagBits::eBottomOfPipe, g_marker_buffer,
		                            FinishedOffset, id);
	}
}

void Report(const char* operation) {
	const std::scoped_lock lock(g_report_mutex);
	if (std::exchange(g_reported, true)) {
		return;
	}
	Write(fmt::format("[DEVLOST] ===== the GPU device was lost, noticed by {} =====\n", operation));
	if (!g_enabled || g_graphics == nullptr) {
		Write("[DEVLOST] the launcher's Device loss report option (--device-loss-report) logs the "
		      "unfinished GPU commands and saves their shaders\n");
		return;
	}
	const auto last = g_next_id.load(std::memory_order_relaxed);
	Write(fmt::format("[DEVLOST] recorded commands={}\n", last));
	ReportFault();
	std::optional<Progress> progress;
	if (g_graphics->nv_checkpoints_enabled) {
		progress = ReportNvCheckpoints();
	}
	if (g_markers != nullptr) {
		progress = Progress {.started = g_markers[0], .finished = g_markers[1]};
		Write(fmt::format("[DEVLOST] AMD markers: last started {} | last finished {}\n",
		                  Describe(progress->started), Describe(progress->finished)));
	}
	const uint32_t focus = progress && progress->finished < last ? progress->finished + 1 : 0;
	if (progress && focus == 0) {
		Write("[DEVLOST] every recorded command finished\n");
	}
	const uint32_t from = focus != 0 ? (focus > ContextEntries / 2 ? focus - ContextEntries / 2 : 1)
	                                 : (last >= ContextEntries ? last - ContextEntries + 1 : 1);
	const uint32_t to   = std::min(last, from + ContextEntries - 1);
	Write(fmt::format("[DEVLOST] recorded commands #{}..#{}:\n", from, to));
	for (uint32_t id = from; id <= to && id != 0; id++) {
		Write(fmt::format("[DEVLOST]   {}{}\n", Describe(id),
		                  id == focus ? "   <== first unfinished" : ""));
	}
	if (focus != 0) {
		SaveUnfinishedShaders(focus, std::max(focus, progress->started));
	}
	Write("[DEVLOST] ===== end =====\n");
}

} // namespace Libs::Graphics::DeviceLossDiag

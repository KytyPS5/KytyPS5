#include "common/abi.h"
#include "libs/libs.h"
#include "libs/errno.h"
#include "loader/symbolDatabase.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <set>
#include <utility>

namespace Libs {

namespace VoiceImpl {

constexpr int32_t VOICE_ERROR_NOT_INIT            = static_cast<int32_t>(0x804E0801u);
constexpr int32_t VOICE_ERROR_ALREADY_INIT        = static_cast<int32_t>(0x804E0802u);
constexpr int32_t VOICE_ERROR_PORT_WITHOUT_DEVICE = static_cast<int32_t>(0x804E0803u);
constexpr int32_t VOICE_ERROR_PORT_INVALID        = static_cast<int32_t>(0x804E0804u);
constexpr int32_t VOICE_ERROR_ARG_INVALID         = static_cast<int32_t>(0x804E0805u);
constexpr int32_t VOICE_ERROR_MEMORY_SIZE         = static_cast<int32_t>(0x804E0806u);
constexpr int32_t VOICE_ERROR_PORT_NOT_FOUND      = static_cast<int32_t>(0x804E0807u);
constexpr int32_t VOICE_ERROR_RESOURCE_FULL       = static_cast<int32_t>(0x804E0808u);
constexpr int32_t VOICE_ERROR_INTERNAL            = static_cast<int32_t>(0x804E0809u);
constexpr int32_t VOICE_ERROR_NEVER_STARTED       = static_cast<int32_t>(0x804E080Au);
constexpr int32_t VOICE_ERROR_SERVICE_ATTACHED    = static_cast<int32_t>(0x804E080Bu);
constexpr int32_t VOICE_ERROR_MEMORY_SIZE_VERSION = static_cast<int32_t>(0x804E080Fu);

constexpr int32_t PORT_IN_DEVICE  = 0;
constexpr int32_t PORT_IN_PCM     = 1;
constexpr int32_t PORT_IN_VOICE   = 2;
constexpr int32_t PORT_OUT_PCM    = 3;
constexpr int32_t PORT_OUT_VOICE  = 4;
constexpr int32_t PORT_OUT_DEVICE = 5;
constexpr int32_t PORT_STATE_READY = 1;

constexpr uint32_t PORT_ID_INVALID = 0xff;
constexpr uint32_t PORT_ID_MAX     = 0x7f;

struct VoiceInitParam {
	int32_t  app_type;
	uint64_t on_event;
	void*    user_data;
	uint8_t  reserved[16];
};

struct VoiceThreadsParams {
	uint32_t mode;
	int32_t  first_priority;
	uint64_t first_affinity;
	int32_t  second_priority;
	uint32_t reserved20;
	uint64_t second_affinity;
	int32_t  third_priority;
	uint32_t reserved36;
	uint64_t third_affinity;
};

struct VoicePortParam {
	int32_t  port_type;
	uint16_t threshold;
	uint16_t mute;
	float    volume;
	union {
		struct {
			int32_t bitrate;
		} voice;
		struct {
			uint32_t buffer_size;
			int32_t  data_type;
			int32_t  sample_rate;
		} pcmaudio;
		struct {
			int32_t user_id;
			int32_t type;
			int32_t index;
		} device;
	};
};

struct VoicePortInfo {
	int32_t   port_type;
	int32_t   state;
	uint32_t* edge;
	uint32_t  byte_count;
	uint32_t  frame_size;
	uint16_t  edge_count;
	uint16_t  reserved;
};

struct VoiceResourceInfo {
	uint16_t max_voice_input_ports;
	uint16_t max_voice_output_ports;
	uint16_t max_device_input_ports;
	uint16_t max_device_output_ports;
};

struct VoiceStartParam {
	void*    container;
	uint32_t mem_size;
	uint8_t  reserved[32 - sizeof(void*) - sizeof(uint32_t)];
};

static_assert(sizeof(VoiceInitParam) == 40);
static_assert(sizeof(VoiceThreadsParams) == 48);
static_assert(sizeof(VoicePortParam) == 24);
static_assert(sizeof(VoicePortInfo) == 32);
static_assert(sizeof(VoiceResourceInfo) == 8);
static_assert(sizeof(VoiceStartParam) == 32);

struct Port {
	int32_t   type        = -1;
	float     volume      = 1.0f;
	uint32_t  bitrate     = 0;
	uint16_t  buffer_size = 0;
	uint16_t  frame_size  = 0;
	bool      muted       = false;
	bool      paused      = false;
};

struct State {
	Common::Mutex                    mutex;
	bool                             initialized   = false;
	bool                             started        = false;
	bool                             ever_started   = false;
	int32_t                          app_type       = 0;
	bool                             muted_all      = false;
	bool                             qa_recording   = false;
	bool                             qos_active     = false;
	float                            vad_adjustment[2]     = {};
	float                            vad_pvt_adjustment[4] = {};
	std::deque<uint32_t>             free_ports;
	std::map<uint32_t, Port>         ports;
	std::set<std::pair<uint32_t, uint32_t>> connections;
};

static State& Get() {
	static State state;
	return state;
}

static bool IsInputPort(int32_t type) {
	return type == PORT_IN_DEVICE || type == PORT_IN_PCM || type == PORT_IN_VOICE;
}

static bool IsVoicePort(int32_t type) {
	return type == PORT_IN_VOICE || type == PORT_OUT_VOICE;
}

static bool VoiceFrame(int32_t bitrate, uint16_t& frame_size, uint16_t& frame_duration) {
	switch (bitrate) {
		case 3850:  frame_size = 20; frame_duration = 40; return true;
		case 4650:  frame_size = 24; frame_duration = 40; return true;
		case 5700:  frame_size = 15; frame_duration = 20; return true;
		case 7300:  frame_size = 19; frame_duration = 20; return true;
		case 11800: frame_size = 15; frame_duration = 10; return true;
		case 12200: frame_size = 16; frame_duration = 10; return true;
		case 14400: frame_size = 27; frame_duration = 15; return true;
		case 16000: frame_size = 20; frame_duration = 10; return true;
		case 22533: frame_size = 43; frame_duration = 15; return true;
		default: return false;
	}
}

static bool ValidThreadSetting(int32_t priority, uint64_t affinity) {
	return priority >= 256 && priority <= 767 && affinity != 0 && (affinity & ~uint64_t {0x1fff}) == 0;
}

//An invalid-port report "not found"; other out-of-range ids report "invalid port".
static int32_t PortIdError(uint32_t port_id) {
	return port_id == PORT_ID_INVALID ? VOICE_ERROR_PORT_NOT_FOUND : VOICE_ERROR_PORT_INVALID;
}

static Port* FindPort(State& state, uint32_t port_id) {
	if (port_id > PORT_ID_MAX) {
		return nullptr;
	}
	const auto it = state.ports.find(port_id);
	return it == state.ports.end() ? nullptr : &it->second;
}

int Initialize(const VoiceInitParam* param, int32_t version) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (state.initialized) {
		return VOICE_ERROR_ALREADY_INIT;
	}
	if (param == nullptr || version != 100) {
		return VOICE_ERROR_ARG_INVALID;
	}
	if (param->app_type != 4 && param->app_type != 0x08000000 && param->app_type != 0x10000000 &&
	    param->app_type != 0x20000000) {
		return VOICE_ERROR_ARG_INVALID;
	}

	state.app_type     = param->app_type;
	state.free_ports.clear();
	for (uint32_t id = 0; id <= PORT_ID_MAX; ++id) {
		state.free_ports.push_back(id);
	}
	state.initialized = true;
	return OK;
}

int SetThreadsParams(const VoiceThreadsParams* params) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (params == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	if (state.started) {
		return VOICE_ERROR_SERVICE_ATTACHED;
	}
	if (params->mode == 0) {
		return OK;
	}
	if (params->mode != 1) {
		return VOICE_ERROR_ARG_INVALID;
	}
	if (!ValidThreadSetting(params->first_priority, params->first_affinity) ||
	    !ValidThreadSetting(params->second_priority, params->second_affinity) ||
	    !ValidThreadSetting(params->third_priority, params->third_affinity)) {
		return VOICE_ERROR_ARG_INVALID;
	}
	return OK;
}

int Start(const VoiceStartParam* param) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (param == nullptr || param->container == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	const uint32_t expected_size =
	    state.app_type == 0x10000000 || state.app_type == 0x20000000 ? 0x40000 : 0xc0000;
	if (param->mem_size != expected_size) {
		return VOICE_ERROR_MEMORY_SIZE;
	}
	if (state.started) {
		return OK;
	}
	state.started      = true;
	state.ever_started = true;
	return OK;
}

int Stop() {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	state.started = false;
	return OK;
}

void SetQoSActive(bool active) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);
	state.qos_active = active;
}

int End() {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (state.qos_active) {
		return VOICE_ERROR_SERVICE_ATTACHED;
	}
	state.ports.clear();
	state.connections.clear();
	state.started      = false;
	state.ever_started = false;
	state.app_type     = 0;
	state.muted_all    = false;
	state.qa_recording = false;
	state.initialized  = false;
	return OK;
}

int CreatePort(uint32_t* port_id, const VoicePortParam* param) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id == nullptr || param == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	*port_id = PORT_ID_INVALID;

	const auto type = param->port_type;
	if (type < PORT_IN_DEVICE || type > PORT_OUT_DEVICE) {
		return VOICE_ERROR_ARG_INVALID;
	}

	uint16_t frame_size     = 512;
	uint16_t frame_duration = 16;
	if (type == PORT_IN_PCM || type == PORT_OUT_PCM) {
		if (param->pcmaudio.sample_rate != 16000 || param->pcmaudio.data_type != 0) {
			return VOICE_ERROR_ARG_INVALID;
		}
	} else if (type == PORT_IN_VOICE || type == PORT_OUT_VOICE) {
		if (!VoiceFrame(param->voice.bitrate, frame_size, frame_duration)) {
			return VOICE_ERROR_ARG_INVALID;
		}
	}

	if (state.free_ports.empty()) {
		return VOICE_ERROR_RESOURCE_FULL;
	}

	uint32_t count     = 0;
	uint32_t pcm_count = 0;
	uint64_t pcm_bytes = 0;
	for (const auto& [id, port]: state.ports) {
		(void)id;
		if (port.type == type) {
			++count;
		}
		if (port.type == PORT_IN_PCM || port.type == PORT_OUT_PCM) {
			++pcm_count;
			pcm_bytes += 2u * port.buffer_size;
		}
	}

	uint16_t buffer_size = 2048;
	if (type == PORT_IN_DEVICE || type == PORT_OUT_DEVICE) {
		const uint32_t limit = type == PORT_OUT_DEVICE && state.app_type == 4 ? 5 : 4;
		if (count == limit) {
			return VOICE_ERROR_RESOURCE_FULL;
		}
		if (type == PORT_IN_DEVICE ? param->device.type != 0
		                           : (param->device.type != 2 && param->device.type != 14)) {
			return VOICE_ERROR_ARG_INVALID;
		}
		buffer_size = 4096;
	} else if (type == PORT_IN_PCM || type == PORT_OUT_PCM) {
		const uint32_t aligned_size =
		    param->pcmaudio.buffer_size - param->pcmaudio.buffer_size % frame_size;
		if (aligned_size < 1024 || aligned_size > 64512) {
			return VOICE_ERROR_ARG_INVALID;
		}
		buffer_size = static_cast<uint16_t>(aligned_size);
		if (type == PORT_IN_PCM && buffer_size / frame_size * frame_duration < param->threshold) {
			return VOICE_ERROR_RESOURCE_FULL;
		}
		const uint32_t limit = state.app_type == 4          ? 128
		                       : state.app_type == 0x08000000 ? 30 : 14;
		const uint64_t byte_limit = state.app_type == 4 || state.app_type == 0x08000000
		                                ? 0x80000
		                                : state.app_type == 0x10000000 ? 0x5000 : 0x10000;
		if (pcm_count == limit || pcm_bytes + 2u * buffer_size > byte_limit) {
			return VOICE_ERROR_RESOURCE_FULL;
		}
	} else {
		if (type == PORT_IN_VOICE && buffer_size / frame_size * frame_duration < param->threshold) {
			return VOICE_ERROR_RESOURCE_FULL;
		}
		const uint32_t limit = state.app_type == 4           ? 0
		                       : type == PORT_OUT_VOICE      ? 4
		                       : state.app_type == 0x20000000 ? 7 : 15;
		if (count == limit) {
			return VOICE_ERROR_RESOURCE_FULL;
		}
	}

	const uint32_t id = state.free_ports.front();
	state.free_ports.pop_front();

	Port port {};
	port.type        = type;
	port.volume      = param->volume;
	port.bitrate     = IsVoicePort(type) ? static_cast<uint32_t>(param->voice.bitrate) : 0;
	port.buffer_size = buffer_size;
	port.frame_size  = frame_size;
	port.muted       = param->mute != 0;
	state.ports.emplace(id, port);
	*port_id = id;
	return OK;
}

int DeletePort(uint32_t port_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	if (!state.ports.contains(port_id)) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	for (auto it = state.connections.begin(); it != state.connections.end();) {
		if (it->first == port_id || it->second == port_id) {
			it = state.connections.erase(it);
		} else {
			++it;
		}
	}
	state.ports.erase(port_id);
	state.free_ports.push_back(port_id);
	return OK;
}

int ConnectIPortToOPort(uint32_t input_port_id, uint32_t output_port_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (input_port_id > PORT_ID_MAX) {
		return PortIdError(input_port_id);
	}
	if (output_port_id > PORT_ID_MAX) {
		return PortIdError(output_port_id);
	}
	const auto in_it  = state.ports.find(input_port_id);
	const auto out_it = state.ports.find(output_port_id);
	if (in_it == state.ports.end() || out_it == state.ports.end()) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	if (!IsInputPort(in_it->second.type) || IsInputPort(out_it->second.type)) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	state.connections.emplace(input_port_id, output_port_id);
	return OK;
}

int DisconnectIPortFromOPort(uint32_t input_port_id, uint32_t output_port_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (input_port_id > PORT_ID_MAX || !state.ports.contains(input_port_id)) {
		return input_port_id > PORT_ID_MAX ? PortIdError(input_port_id) : VOICE_ERROR_PORT_NOT_FOUND;
	}
	if (output_port_id > PORT_ID_MAX) {
		return PortIdError(output_port_id);
	}
	if (!state.ports.contains(output_port_id) ||
	    state.connections.erase({input_port_id, output_port_id}) == 0) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	return OK;
}

int ReadFromOPort(uint32_t output_port_id, void* data, uint32_t* size) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (output_port_id > PORT_ID_MAX) {
		return PortIdError(output_port_id);
	}
	if (data == nullptr || size == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	const auto port = FindPort(state, output_port_id);
	if (port == nullptr || IsInputPort(port->type)) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	*size = 0;
	return OK;
}

int WriteToIPort(uint32_t input_port_id, const void* data, uint32_t* size, int16_t /*frame_gaps*/) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (input_port_id > PORT_ID_MAX) {
		return PortIdError(input_port_id);
	}
	if (data == nullptr || size == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	const auto port = FindPort(state, input_port_id);
	if (port == nullptr || !IsInputPort(port->type)) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	*size = 0;
	return OK;
}

int GetPortInfo(uint32_t port_id, VoicePortInfo* info) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	if (info == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	const auto port = FindPort(state, port_id);
	if (port == nullptr) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	if (!state.ever_started) {
		std::memset(info, 0, sizeof(*info));
		return VOICE_ERROR_NEVER_STARTED;
	}
	uint32_t edge_count = 0;
	for (const auto& [in_id, out_id]: state.connections) {
		if (in_id == port_id || out_id == port_id) {
			++edge_count;
		}
	}
	info->port_type  = port->type;
	info->state      = PORT_STATE_READY;
	info->byte_count = 0;
	info->frame_size = port->bitrate != 0 ? port->frame_size : 2;
	info->edge_count = static_cast<uint16_t>(edge_count);
	return OK;
}

int GetPortAttr(uint32_t port_id, int32_t attr, void* value, int32_t size) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	if (value == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	int32_t expected_size;
	switch (attr) {
		case 1000:
		case 1001:
		case 2000:
		case 2002: expected_size = 1; break;
		case 1002:
		case 2001: expected_size = 4; break;
		case 1003: expected_size = 2; break;
		default: return VOICE_ERROR_ARG_INVALID;
	}
	if (size != expected_size) {
		return VOICE_ERROR_ARG_INVALID;
	}
	const auto port = FindPort(state, port_id);
	if (port == nullptr) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	const auto required_type = attr == 1003 ? PORT_OUT_DEVICE : PORT_IN_DEVICE;
	if (port->type != required_type) {
		return VOICE_ERROR_ARG_INVALID;
	}
	if (attr == 1001) {
		*static_cast<uint8_t*>(value) = 0;
		return OK;
	}
	return VOICE_ERROR_INTERNAL;
}

int GetBitRate(uint32_t port_id, uint32_t* bitrate) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	if (bitrate == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	const auto port = FindPort(state, port_id);
	if (port == nullptr || !IsVoicePort(port->type)) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	*bitrate = port->bitrate;
	return OK;
}

int SetVolume(uint32_t port_id, float volume) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	const auto port = FindPort(state, port_id);
	if (port == nullptr) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	port->volume = std::isfinite(volume) ? volume : 0.0f;
	return OK;
}

int GetVolume(uint32_t port_id, float* volume) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	if (volume == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	const auto port = FindPort(state, port_id);
	if (port == nullptr) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	*volume = port->volume;
	return OK;
}

int SetMuteFlag(uint32_t port_id, uint8_t muted) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	const auto port = FindPort(state, port_id);
	if (port == nullptr) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	port->muted = muted != 0;
	return OK;
}

int GetMuteFlag(uint32_t port_id, bool* muted) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	if (muted == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	const auto port = FindPort(state, port_id);
	if (port == nullptr) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	*muted = port->muted || state.muted_all;
	return OK;
}

int SetMuteFlagAll(bool muted) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	state.muted_all = muted;
	return OK;
}

int PausePort(uint32_t port_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	const auto port = FindPort(state, port_id);
	if (port == nullptr) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	port->paused = true;
	return OK;
}

int ResumePort(uint32_t port_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	const auto port = FindPort(state, port_id);
	if (port == nullptr) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	port->paused = false;
	return OK;
}

int PausePortAll() {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	return OK;
}

int ResumePortAll() {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	return OK;
}

int ResetPort(uint32_t port_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	const auto port = FindPort(state, port_id);
	if (port == nullptr) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	if (state.started && (port->type == PORT_IN_DEVICE || port->type == PORT_OUT_DEVICE)) {
		return VOICE_ERROR_INTERNAL;
	}
	return OK;
}

int EnableChat() {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	return VOICE_ERROR_INTERNAL;
}

int DisableChat() {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	return VOICE_ERROR_INTERNAL;
}

int GetResourceInfo(VoiceResourceInfo* info) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (info == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	VoiceResourceInfo local {};
	switch (state.app_type) {
		case 4: local = {0, 0, 4, 5}; break;
		case 0x08000000:
		case 0x10000000: local = {15, 4, 4, 4}; break;
		case 0x20000000: local = {7, 4, 4, 4}; break;
		default: return VOICE_ERROR_INTERNAL;
	}
	*info = local;
	return OK;
}

int GetMemorySize(uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*,
                  uint32_t*, uint32_t*, uint32_t* size) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (size == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	*size = 0;
	return VOICE_ERROR_MEMORY_SIZE_VERSION;
}

int SetBitRate(uint32_t port_id, uint32_t bitrate) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	const auto port = FindPort(state, port_id);
	if (port == nullptr) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	if (!IsVoicePort(port->type)) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	if (bitrate > INT32_MAX) {
		return VOICE_ERROR_ARG_INVALID;
	}
	uint16_t frame_size = 0;
	uint16_t frame_duration = 0;
	if (!VoiceFrame(static_cast<int32_t>(bitrate), frame_size, frame_duration)) {
		return VOICE_ERROR_ARG_INVALID;
	}
	port->bitrate    = bitrate;
	port->frame_size = frame_size;
	return OK;
}

int UpdatePort(uint32_t port_id, const VoicePortParam* param) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	if (param == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	const auto port = FindPort(state, port_id);
	if (port == nullptr) {
		return VOICE_ERROR_PORT_NOT_FOUND;
	}
	if (param->port_type != port->type) {
		return VOICE_ERROR_ARG_INVALID;
	}
	uint16_t frame_size     = port->frame_size;
	uint16_t frame_duration = 0;
	const bool voice_port   = IsVoicePort(port->type);
	if (voice_port && !VoiceFrame(param->voice.bitrate, frame_size, frame_duration)) {
		return VOICE_ERROR_ARG_INVALID;
	}
	port->muted  = param->mute != 0;
	port->volume = std::isfinite(param->volume) ? param->volume : 0.0f;
	if (voice_port) {
		port->bitrate    = static_cast<uint32_t>(param->voice.bitrate);
		port->frame_size = frame_size;
	}
	return OK;
}

int Update() {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	return state.initialized ? OK : VOICE_ERROR_NOT_INIT;
}

int DeviceInCustomerData(uint32_t port_id, const void* data, uint32_t /*size*/, float* gain) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	if (data == nullptr || gain == nullptr) {
		return VOICE_ERROR_ARG_INVALID;
	}
	if (!std::isfinite(*gain) || *gain < 0.0f) {
		return VOICE_ERROR_ARG_INVALID;
	}
	if (port_id > PORT_ID_MAX) {
		return PortIdError(port_id);
	}
	const auto port = FindPort(state, port_id);
	if (port == nullptr) {
		return VOICE_ERROR_PORT_INVALID;
	}
	if (port->type != PORT_IN_DEVICE) {
		return VOICE_ERROR_INTERNAL;
	}
	return VOICE_ERROR_PORT_WITHOUT_DEVICE;
}

int QAEnableRecording() {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return VOICE_ERROR_NOT_INIT;
	}
	state.qa_recording = true;
	return OK;
}

void VADAdjustment(float param1, float param2) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);
	state.vad_adjustment[0] = param1;
	state.vad_adjustment[1] = param2;
}

void VADPVTAdjustment(float param1, float param2, float param3, float param4) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);
	state.vad_pvt_adjustment[0] = param1;
	state.vad_pvt_adjustment[1] = param2;
	state.vad_pvt_adjustment[2] = param3;
	state.vad_pvt_adjustment[3] = param4;
}

int VADSetVersion(int32_t version) {
	return version == 0 || version == 1 ? OK : VOICE_ERROR_ARG_INVALID;
}

} // namespace VoiceImpl

namespace LibVoice {

LIB_NAME("Voice", "Voice");

using VoiceImpl::VoiceInitParam;
using VoiceImpl::VoiceThreadsParams;
using VoiceImpl::VoicePortParam;
using VoiceImpl::VoicePortInfo;
using VoiceImpl::VoiceResourceInfo;
using VoiceImpl::VoiceStartParam;

static int KYTY_SYSV_ABI VoiceInit(VoiceInitParam* param, int32_t version) {
	PRINT_NAME();
	return VoiceImpl::Initialize(param, version);
}

static int KYTY_SYSV_ABI VoiceInitHQ(VoiceInitParam* param, int32_t version) {
	PRINT_NAME();
	return VoiceImpl::Initialize(param, version);
}

static int KYTY_SYSV_ABI VoiceSetThreadsParams(VoiceThreadsParams* params) {
	PRINT_NAME();
	return VoiceImpl::SetThreadsParams(params);
}

static int KYTY_SYSV_ABI VoiceStart(const VoiceStartParam* param) {
	PRINT_NAME();
	return VoiceImpl::Start(param);
}

static int KYTY_SYSV_ABI VoiceStop() {
	PRINT_NAME();
	return VoiceImpl::Stop();
}

static int KYTY_SYSV_ABI VoiceEnd() {
	PRINT_NAME();
	return VoiceImpl::End();
}

static int KYTY_SYSV_ABI VoiceCreatePort(uint32_t* port_id, const VoicePortParam* param) {
	PRINT_NAME();
	return VoiceImpl::CreatePort(port_id, param);
}

static int KYTY_SYSV_ABI VoiceDeletePort(uint32_t port_id) {
	PRINT_NAME();
	return VoiceImpl::DeletePort(port_id);
}

static int KYTY_SYSV_ABI VoiceConnectIPortToOPort(uint32_t input_port_id, uint32_t output_port_id) {
	PRINT_NAME();
	return VoiceImpl::ConnectIPortToOPort(input_port_id, output_port_id);
}

static int KYTY_SYSV_ABI VoiceDisconnectIPortFromOPort(uint32_t input_port_id, uint32_t output_port_id) {
	PRINT_NAME();
	return VoiceImpl::DisconnectIPortFromOPort(input_port_id, output_port_id);
}

static int KYTY_SYSV_ABI VoiceReadFromOPort(uint32_t output_port_id, void* data, uint32_t* size) {
	PRINT_NAME();
	return VoiceImpl::ReadFromOPort(output_port_id, data, size);
}

static int KYTY_SYSV_ABI VoiceWriteToIPort(uint32_t input_port_id, const void* data, uint32_t* size,
                                           int16_t frame_gaps) {
	PRINT_NAME();
	return VoiceImpl::WriteToIPort(input_port_id, data, size, frame_gaps);
}

static int KYTY_SYSV_ABI VoiceGetPortInfo(uint32_t port_id, VoicePortInfo* info) {
	PRINT_NAME();
	return VoiceImpl::GetPortInfo(port_id, info);
}

static int KYTY_SYSV_ABI VoiceGetPortAttr(uint32_t port_id, int32_t attr, void* value, int32_t size) {
	PRINT_NAME();
	return VoiceImpl::GetPortAttr(port_id, attr, value, size);
}

static int KYTY_SYSV_ABI VoiceGetBitRate(uint32_t port_id, uint32_t* bitrate) {
	PRINT_NAME();
	return VoiceImpl::GetBitRate(port_id, bitrate);
}

static int KYTY_SYSV_ABI VoiceSetVolume(uint32_t port_id, float volume) {
	PRINT_NAME();
	return VoiceImpl::SetVolume(port_id, volume);
}

static int KYTY_SYSV_ABI VoiceGetVolume(uint32_t port_id, float* volume) {
	PRINT_NAME();
	return VoiceImpl::GetVolume(port_id, volume);
}

static int KYTY_SYSV_ABI VoiceGetMemorySize(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                            uint32_t, uint32_t, uint32_t, uint32_t* size) {
	PRINT_NAME();
	return VoiceImpl::GetMemorySize(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, size);
}

static int KYTY_SYSV_ABI VoicePausePort(uint32_t port_id) {
	PRINT_NAME();
	return VoiceImpl::PausePort(port_id);
}

static int KYTY_SYSV_ABI VoiceResumePort(uint32_t port_id) {
	PRINT_NAME();
	return VoiceImpl::ResumePort(port_id);
}

static int KYTY_SYSV_ABI VoicePausePortAll() {
	PRINT_NAME();
	return VoiceImpl::PausePortAll();
}

static int KYTY_SYSV_ABI VoiceResumePortAll() {
	PRINT_NAME();
	return VoiceImpl::ResumePortAll();
}

static int KYTY_SYSV_ABI VoiceResetPort(uint32_t port_id) {
	PRINT_NAME();
	return VoiceImpl::ResetPort(port_id);
}

static int KYTY_SYSV_ABI VoiceEnableChat() {
	PRINT_NAME();
	return VoiceImpl::EnableChat();
}

static int KYTY_SYSV_ABI VoiceDisableChat() {
	PRINT_NAME();
	return VoiceImpl::DisableChat();
}

static int KYTY_SYSV_ABI VoiceSetMuteFlag(uint32_t port_id, uint8_t muted) {
	PRINT_NAME();
	return VoiceImpl::SetMuteFlag(port_id, muted);
}

static int KYTY_SYSV_ABI VoiceGetMuteFlag(uint32_t port_id, bool* muted) {
	PRINT_NAME();
	return VoiceImpl::GetMuteFlag(port_id, muted);
}

static int KYTY_SYSV_ABI VoiceSetMuteFlagAll(bool muted) {
	PRINT_NAME();
	return VoiceImpl::SetMuteFlagAll(muted);
}

static int KYTY_SYSV_ABI VoiceGetResourceInfo(VoiceResourceInfo* info) {
	PRINT_NAME();
	return VoiceImpl::GetResourceInfo(info);
}

static int KYTY_SYSV_ABI VoiceSetBitRate(uint32_t port_id, uint32_t bitrate) {
	PRINT_NAME();
	return VoiceImpl::SetBitRate(port_id, bitrate);
}

static int KYTY_SYSV_ABI VoiceUpdatePort(uint32_t port_id, const VoicePortParam* param) {
	PRINT_NAME();
	return VoiceImpl::UpdatePort(port_id, param);
}

static int KYTY_SYSV_ABI VoiceUpdate() {
	PRINT_NAME();
	return VoiceImpl::Update();
}

static int KYTY_SYSV_ABI VoiceDeviceInCustomerData(uint32_t port_id, const void* data, uint32_t size,
                                                   float* gain) {
	PRINT_NAME();
	return VoiceImpl::DeviceInCustomerData(port_id, data, size, gain);
}

static int KYTY_SYSV_ABI VoiceQAEnableRecording() {
	PRINT_NAME();
	return VoiceImpl::QAEnableRecording();
}

static void KYTY_SYSV_ABI VoiceVADAdjustment(float param1, float param2) {
	PRINT_NAME();
	VoiceImpl::VADAdjustment(param1, param2);
}

static void KYTY_SYSV_ABI VoiceVADPVTAdjustment(float param1, float param2, float param3, float param4) {
	PRINT_NAME();
	VoiceImpl::VADPVTAdjustment(param1, param2, param3, param4);
}

static int KYTY_SYSV_ABI VoiceVADSetVersion(int32_t version) {
	PRINT_NAME();
	return VoiceImpl::VADSetVersion(version);
}

LIB_DEFINE(InitVoice_1_Voice) {
	LIB_FUNC("9TrhuGzberQ", VoiceInit);
	LIB_FUNC("IPHvnM5+g04", VoiceInitHQ);
	LIB_FUNC("clyKUyi3RYU", VoiceSetThreadsParams);
	LIB_FUNC("54phPH2LZls", VoiceStart);
	LIB_FUNC("Ao2YNSA7-Qo", VoiceStop);
	LIB_FUNC("Oo0S5PH7FIQ", VoiceEnd);
	LIB_FUNC("nXpje5yNpaE", VoiceCreatePort);
	LIB_FUNC("b7kJI+nx2hg", VoiceDeletePort);
	LIB_FUNC("oV9GAdJ23Gw", VoiceConnectIPortToOPort);
	LIB_FUNC("ajVj3QG2um4", VoiceDisconnectIPortFromOPort);
	LIB_FUNC("cQ6DGsQEjV4", VoiceReadFromOPort);
	LIB_FUNC("YeJl6yDlhW0", VoiceWriteToIPort);
	LIB_FUNC("CrLqDwWLoXM", VoiceGetPortInfo);
	LIB_FUNC("elcxZTEfHZM", VoiceGetPortAttr);
	LIB_FUNC("cJLufzou6bc", VoiceGetBitRate);
	LIB_FUNC("QBFoAIjJoXQ", VoiceSetVolume);
	LIB_FUNC("jjkCjneOYSs", VoiceGetVolume);
	LIB_FUNC("4s3lpDzi0as", VoiceGetMemorySize);
	LIB_FUNC("x0slGBQW+wY", VoicePausePort);
	LIB_FUNC("gAgN+HkiEzY", VoiceResumePort);
	LIB_FUNC("Dinob0yMRl8", VoicePausePortAll);
	LIB_FUNC("jbkJFmOZ9U0", VoiceResumePortAll);
	LIB_FUNC("udAxvCePkUs", VoiceResetPort);
	LIB_FUNC("lLkJVewQK68", VoiceEnableChat);
	LIB_FUNC("xHSNCLrQq3A", VoiceDisableChat);
	LIB_FUNC("gwUynkEgNFY", VoiceSetMuteFlag);
	LIB_FUNC("Pc4z1QjForU", VoiceGetMuteFlag);
	LIB_FUNC("oUha0S-Ij9Q", VoiceSetMuteFlagAll);
	LIB_FUNC("Z6QV6j7igvE", VoiceGetResourceInfo);
	LIB_FUNC("TexwmOHQsDg", VoiceSetBitRate);
	LIB_FUNC("jSZNP7xJrcw", VoiceUpdatePort);
	LIB_FUNC("Y9dqIPR0Er4", VoiceUpdate);
	LIB_FUNC("WxrYyOK7Las", VoiceDeviceInCustomerData);
	LIB_FUNC("SK8bEyT33Ww", VoiceQAEnableRecording);
	LIB_FUNC("hg9T73LlRiU", VoiceVADAdjustment);
	LIB_FUNC("wXCMy4EwaLE", VoiceVADPVTAdjustment);
	LIB_FUNC("wFeAxEeEi-8", VoiceVADSetVersion);
}

} // namespace LibVoice

namespace LibVoiceChat {

LIB_NAME("VoiceChat", "VoiceChat");

constexpr int32_t VOICECHAT_ERROR_SIGNED_OUT = static_cast<int32_t>(0x80550006u);

static int KYTY_SYSV_ABI VoiceChatOk() {
	PRINT_NAME();
	return OK;
}

static int KYTY_SYSV_ABI VoiceChatSignedOut() {
	PRINT_NAME();
	return VOICECHAT_ERROR_SIGNED_OUT;
}

LIB_DEFINE(InitVoice_1_VoiceChat) {
	LIB_FUNC("spdS-hedavE", VoiceChatOk); // sceVoiceChatInitialize
	LIB_FUNC("j43P62s5SX4", VoiceChatOk); // sceVoiceChatTerminate
	LIB_FUNC("Ptmkf9UnWBg", VoiceChatOk); // sceVoiceChatRegisterHandlers
	LIB_FUNC("ajXKK3BOVc8", VoiceChatOk); // sceVoiceChatRegisterMicEventHandler
	LIB_FUNC("hVf-dQZU4nE", VoiceChatOk); // sceVoiceChatRegisterMicEventHandler2
	LIB_FUNC("Jra48Mpq8+Q", VoiceChatOk); // sceVoiceChatUnregisterMicEventHandler2
	LIB_FUNC("X8PFsyb2UTk", VoiceChatOk); // sceVoiceChatUnregisterMicEventHandler
	LIB_FUNC("CscDZAFA5+c", VoiceChatOk); // sceVoiceChatProcessEvent
	LIB_FUNC("Y7dfjheVMFQ", VoiceChatOk); // sceVoiceChatPRocessEvent
	LIB_FUNC("eEMpsX1fGHU", VoiceChatOk); // sceVoiceChatDeleteRequest
	LIB_FUNC("07Dax1oKoV8", VoiceChatOk); // sceVoiceChatAbortRequest
	LIB_FUNC("Woveyx9jX5g", VoiceChatOk); // sceVoiceChatRegisterChannelEventHandler
	LIB_FUNC("80FQ0y40KX8", VoiceChatOk); // sceVoiceChatRegisterDaemonEventHandler
	LIB_FUNC("+SyqHVdjCtg", VoiceChatOk); // sceVoiceChatRegisterMemberEventHandler
	LIB_FUNC("G4LfZIDbGac", VoiceChatOk); // sceVoiceChatRegisterRangedMemberEventHandler
	LIB_FUNC("g8ElF8fTEWY", VoiceChatOk); // sceVoiceChatRegisterPartyUserStateChangedHandler
	LIB_FUNC("iNG7ompijf8", VoiceChatOk); // sceVoiceChatRegisterVoiceEventHandler
	LIB_FUNC("MYpfQ35rxcE", VoiceChatOk); // sceVoiceChatUnregisterChannelEventHandler
	LIB_FUNC("mIfgVnQWryE", VoiceChatOk); // sceVoiceChatUnregisterDaemonEventHandler
	LIB_FUNC("SY8XnIb+Tr0", VoiceChatOk); // sceVoiceChatUnregisterMemberEventHandler
	LIB_FUNC("8lJ9lIurqsE", VoiceChatOk); // sceVoiceChatUnregisterRangedMemberEventHandler
	LIB_FUNC("xPpcNY1gVTs", VoiceChatOk); // sceVoiceChatUnregisterPartyUserStateChangedHandler
	LIB_FUNC("N2fHxrJvZJo", VoiceChatOk); // sceVoiceChatUnregisterVoiceEventHandler
	LIB_FUNC("oePYzcRsvMI", VoiceChatOk); // sceVoiceChatStartAccessibilityEvent
	LIB_FUNC("lfTlK1L84SY", VoiceChatOk); // sceVoiceChatStartChannelEvent
	LIB_FUNC("ETZHsR12cGM", VoiceChatOk); // sceVoiceChatStartDaemonEvent
	LIB_FUNC("pTXebzR0hWM", VoiceChatOk); // sceVoiceChatStartMemberEvent
	LIB_FUNC("2BhKuOJW09M", VoiceChatOk); // sceVoiceChatStartRangedMemberEvent
	LIB_FUNC("aGXepxvA+cc", VoiceChatOk); // sceVoiceChatStartVoiceEvent
	LIB_FUNC("zI0DRzXCBWU", VoiceChatOk); // sceVoiceChatStopAccessibilityEvent
	LIB_FUNC("o4TT-+bt1RE", VoiceChatOk); // sceVoiceChatStopChannelEvent
	LIB_FUNC("4B9d4cnI8DM", VoiceChatOk); // sceVoiceChatStopDaemonEvent
	LIB_FUNC("cV29Hb79uCo", VoiceChatOk); // sceVoiceChatStopMemberEvent
	LIB_FUNC("hGNnGWatphA", VoiceChatOk); // sceVoiceChatStopRangedMemberEvent
	LIB_FUNC("dTm0bY7VW7c", VoiceChatOk); // sceVoiceChatStopVoiceEvent

	LIB_FUNC("hR8-CKMl2JQ", VoiceChatSignedOut); // sceVoiceChatCreateRequest
	LIB_FUNC("lm9JTst2v74", VoiceChatSignedOut); // sceVoiceChatRequest
	LIB_FUNC("VjkR34-8hmk", VoiceChatSignedOut); // sceVoiceChatRequest0
	LIB_FUNC("Er7POfIDaAU", VoiceChatSignedOut); // sceVoiceChatRequest1
	LIB_FUNC("e0zS+C5zV-A", VoiceChatSignedOut); // sceVoiceChatRequestAcsTts
	LIB_FUNC("QAHyMBJsWtY", VoiceChatSignedOut); // sceVoiceChatRequestAction
	LIB_FUNC("NP9VowZ2OEA", VoiceChatSignedOut); // sceVoiceChatRequestSetMemberVolume
	LIB_FUNC("po9eImAEhY4", VoiceChatSignedOut); // sceVoiceChatRequestRegisterSession
	LIB_FUNC("q75YGaxUT3s", VoiceChatSignedOut); // sceVoiceChatRequestUnregisterSession
	LIB_FUNC("y7MgGX889Mo", VoiceChatSignedOut); // sceVoiceChatRequestCreateGameSessionVoiceChatChannel
	LIB_FUNC("7bu++dneYUU", VoiceChatSignedOut); // sceVoiceChatRequestDeleteGameSessionVoiceChatChannel
	LIB_FUNC("hpG+mR4EbpE", VoiceChatSignedOut); // sceVoiceChatRequestJoinGameSessionVoiceChatChannel
	LIB_FUNC("S+mOdmysfhw", VoiceChatSignedOut); // sceVoiceChatRequestLeaveGameSessionVoiceChatChannel
	LIB_FUNC("hcB56mjq-i4", VoiceChatSignedOut); // sceVoiceChatRequestUpdateGameSessionVoiceChatChannelName
	LIB_FUNC("sW3km27c12M", VoiceChatSignedOut); // sceVoiceChatRequestCreatePlayerSessionVoiceChatChannel
	LIB_FUNC("zbKF-ejbR0Q", VoiceChatSignedOut); // sceVoiceChatRequestDeletePlayerSessionVoiceChatChannel
	LIB_FUNC("X3BWlTuErbk", VoiceChatSignedOut); // sceVoiceChatRequestJoinPlayerSessionVoiceChatChannel
	LIB_FUNC("0rKMjtnMATU", VoiceChatSignedOut); // sceVoiceChatRequestLeavePlayerSessionVoiceChatChannel
	LIB_FUNC("iaiPHdqpfdk", VoiceChatSignedOut); // sceVoiceChatRequestUpdatePlayerSessionVoiceChatChannelName
	LIB_FUNC("8jiB8eq+BkM", VoiceChatSignedOut); // sceVoiceChatRequestCreateVoiceChatGroup
	LIB_FUNC("ZpO7G7+nd2E", VoiceChatSignedOut); // sceVoiceChatRequestDeleteVoiceChatGroup
	LIB_FUNC("aT9KhNAu0RY", VoiceChatSignedOut); // sceVoiceChatRequestJoinVoiceChatGroup
	LIB_FUNC("uWNeRp70BRw", VoiceChatSignedOut); // sceVoiceChatRequestLeaveVoiceChatGroup
	LIB_FUNC("3zxg2sNJtUo", VoiceChatSignedOut); // sceVoiceChatGetActiveChannel
	LIB_FUNC("wOgJGhjCAmw", VoiceChatSignedOut); // sceVoiceChatGetChannelMemberActiveChannelMatchingState
	LIB_FUNC("iEEU+O+wPfM", VoiceChatSignedOut); // sceVoiceChatGetChannelMemberVoiceConnectionState
	LIB_FUNC("FNzy4vvhlPY", VoiceChatSignedOut); // sceVoiceChatGetChatChannelMemberInfoList
	LIB_FUNC("g3CyiTf6nMY", VoiceChatSignedOut); // sceVoiceChatGetChatGroupMemberInfoList
	LIB_FUNC("ai3eCxzTopg", VoiceChatSignedOut); // sceVoiceChatGetMicState
	LIB_FUNC("g0WconwlR9Q", VoiceChatSignedOut); // sceVoiceChatGetUserVoiceVolumeGain
	LIB_FUNC("KYm0FsNI9G0", VoiceChatSignedOut); // sceVoiceChatSetUserVoiceVolumeGain
}

} // namespace LibVoiceChat

namespace LibVoiceQoS {

LIB_NAME("VoiceQoS", "VoiceQoS");

namespace VoiceQoSImpl {

constexpr int32_t QOS_ERROR_NOT_INIT     = static_cast<int32_t>(0x804E0901u);
constexpr int32_t QOS_ERROR_ARG_INVALID  = static_cast<int32_t>(0x804E0902u);
constexpr int32_t QOS_ERROR_INITIALIZED  = static_cast<int32_t>(0x804E0905u);
constexpr int32_t QOS_ERROR_LIMIT        = static_cast<int32_t>(0x804E0907u);
constexpr int32_t QOS_ERROR_INTERNAL     = static_cast<int32_t>(0x804E0908u);

constexpr uint32_t QOS_MEMORY_SIZE       = 0x40000;
constexpr int32_t  QOS_APP_TYPE_GAME     = 0x20000000;
constexpr int32_t  QOS_APP_TYPE_10000000 = 0x10000000;
constexpr int32_t  CONNECTION_ATTR_MAX_BITRATE = 4;
constexpr int32_t  CONNECTION_ATTR_BITRATE     = 9;
constexpr size_t   CONNECTION_RECORDS         = 15;
constexpr float    STATUS_TIMEOUT_SECONDS     = 120.0f;
constexpr int32_t  VOICE_PORT_IN_DEVICE  = 0;
constexpr int32_t  VOICE_PORT_OUT_DEVICE = 5;
constexpr int32_t  VOICE_PORT_IN_VOICE   = 2;
constexpr uint16_t VOICE_PORT_THRESHOLD  = 100;
constexpr int32_t  VOICE_DEVICE_INPUT    = 0;
constexpr int32_t  VOICE_DEVICE_OUTPUT   = 2;

constexpr int32_t VOICE_QOS_BITRATES[] = {3850,  4650,  5700,  7300,  14400, 16000,
                                          22533, 24000, 28000, 32000, 36000, 40000,
                                          44000, 48000};

struct Endpoint {
	uint32_t in_port  = 0;
	uint32_t out_port = 0;
};

struct Connection {
	int32_t                                local      = -1;
	int32_t                                remote     = -1;
	std::chrono::steady_clock::time_point reset_time {};
};

struct ConnectionBitrate {
	int32_t maximum = 0;
	int32_t current = 0;
};

struct State {
	Common::Mutex                                  mutex;
	bool                                           initialized = false;
	int32_t                                        app_type    = 0;
	int32_t                                        endpoint_limit = 0;
	std::array<ConnectionBitrate, CONNECTION_RECORDS> bitrates {};
	std::map<int32_t, Endpoint>                    locals;
	std::map<int32_t, Endpoint>                    remotes;
	std::map<int32_t, Connection>                  connections;
	bool                                           packet_traffic = false;
};

static State& Get() {
	static State state;
	return state;
}

static int32_t BitrateCap(const State& state) {
	return state.app_type == QOS_APP_TYPE_10000000 ? 22533 : 7300;
}

static int32_t QuantizeBitrate(int32_t bitrate) {
	int32_t result = VOICE_QOS_BITRATES[0];
	for (const int32_t supported: VOICE_QOS_BITRATES) {
		if (bitrate >= supported) {
			result = supported;
		}
	}
	return result;
}

int Initialize(void* mem_block, uint32_t mem_size, int32_t app_type) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (state.initialized) {
		return QOS_ERROR_INITIALIZED;
	}
	if (mem_block == nullptr || mem_size != QOS_MEMORY_SIZE ||
	    (app_type != QOS_APP_TYPE_GAME && app_type != QOS_APP_TYPE_10000000)) {
		return QOS_ERROR_ARG_INVALID;
	}

	VoiceImpl::VoiceInitParam init_param {};
	init_param.app_type = app_type;
	int result = VoiceImpl::Initialize(&init_param, 100);
	if (result != OK) {
		return result;
	}

	VoiceImpl::VoiceStartParam start_param {};
	start_param.container = mem_block;
	start_param.mem_size  = mem_size;
	result                = VoiceImpl::Start(&start_param);
	if (result != OK) {
		VoiceImpl::End();
		return result;
	}

	state.endpoint_limit = app_type == QOS_APP_TYPE_10000000 ? 15 : 7;
	state.app_type       = app_type;
	const ConnectionBitrate initial {BitrateCap(state), 3850};
	state.bitrates.fill(initial);
	state.initialized = true;
	VoiceImpl::SetQoSActive(true);
	return OK;
}

int End() {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	for (const auto& [id, endpoint]: state.locals) {
		(void)id;
		VoiceImpl::DeletePort(endpoint.in_port);
		VoiceImpl::DeletePort(endpoint.out_port);
	}
	for (const auto& [id, endpoint]: state.remotes) {
		(void)id;
		VoiceImpl::DeletePort(endpoint.in_port);
	}
	state.connections.clear();
	state.locals.clear();
	state.remotes.clear();
	state.initialized = false;
	VoiceImpl::SetQoSActive(false);
	VoiceImpl::Stop();
	return VoiceImpl::End();
}

int Terminate() {
	return End();
}

int CreateLocalEndpoint(int32_t* local_id, int32_t user_id, int32_t device_in_id, int32_t device_out_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (local_id == nullptr) {
		return QOS_ERROR_ARG_INVALID;
	}
	if (user_id == -1 || !state.locals.empty()) {
		*local_id = -1;
		return QOS_ERROR_LIMIT;
	}

	VoiceImpl::VoicePortParam in_param {};
	in_param.port_type         = VOICE_PORT_IN_DEVICE;
	in_param.volume            = 1.0f;
	in_param.device.user_id    = user_id;
	in_param.device.type       = VOICE_DEVICE_INPUT;
	in_param.device.index      = device_in_id;
	uint32_t in_port           = 0;
	int result                 = VoiceImpl::CreatePort(&in_port, &in_param);
	if (result != OK) {
		return result;
	}

	VoiceImpl::VoicePortParam out_param = in_param;
	out_param.port_type                 = VOICE_PORT_OUT_DEVICE;
	out_param.device.type               = VOICE_DEVICE_OUTPUT;
	out_param.device.index              = device_out_id;
	uint32_t out_port                   = 0;
	result                              = VoiceImpl::CreatePort(&out_port, &out_param);
	if (result != OK) {
		VoiceImpl::DeletePort(in_port);
		return result;
	}

	*local_id = 0;
	state.locals.emplace(0, Endpoint {in_port, out_port});
	return OK;
}

int DeleteLocalEndpoint(int32_t local_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (local_id != 0) {
		return QOS_ERROR_ARG_INVALID;
	}
	const auto found = state.locals.find(local_id);
	if (found == state.locals.end()) {
		return QOS_ERROR_ARG_INVALID;
	}
	VoiceImpl::DeletePort(found->second.in_port);
	const int result = VoiceImpl::DeletePort(found->second.out_port);
	state.locals.erase(found);
	for (auto it = state.connections.begin(); it != state.connections.end();) {
		if (it->second.local == local_id) {
			it = state.connections.erase(it);
		} else {
			++it;
		}
	}
	return result;
}

int CreateRemoteEndpoint(int32_t* remote_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (remote_id == nullptr) {
		return QOS_ERROR_ARG_INVALID;
	}
	int32_t slot = -1;
	for (int32_t id = 0; id < state.endpoint_limit; ++id) {
		if (!state.remotes.contains(id)) {
			slot = id;
			break;
		}
	}
	if (slot < 0) {
		*remote_id = -1;
		return QOS_ERROR_LIMIT;
	}

	VoiceImpl::VoicePortParam param {};
	param.port_type         = VOICE_PORT_IN_VOICE;
	param.threshold         = VOICE_PORT_THRESHOLD;
	param.volume            = 1.0f;
	param.voice.bitrate     = BitrateCap(state);
	uint32_t in_port        = 0;
	const int result        = VoiceImpl::CreatePort(&in_port, &param);
	if (result != OK) {
		return result;
	}
	*remote_id = slot;
	state.remotes.emplace(slot, Endpoint {in_port, 0});
	return OK;
}

int DeleteRemoteEndpoint(int32_t remote_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	const auto found = state.remotes.find(remote_id);
	if (found == state.remotes.end()) {
		return QOS_ERROR_ARG_INVALID;
	}
	VoiceImpl::DeletePort(found->second.in_port);
	state.remotes.erase(found);
	for (auto it = state.connections.begin(); it != state.connections.end();) {
		if (it->second.remote == remote_id) {
			it = state.connections.erase(it);
		} else {
			++it;
		}
	}
	return OK;
}

int Connect(int32_t* connection_id, int32_t local_id, int32_t remote_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (connection_id == nullptr || local_id != 0 || remote_id < 0 || remote_id >= state.endpoint_limit) {
		return QOS_ERROR_ARG_INVALID;
	}
	if (!state.locals.contains(local_id) || !state.remotes.contains(remote_id)) {
		return QOS_ERROR_ARG_INVALID;
	}
	for (int32_t candidate = 0; candidate < state.endpoint_limit; ++candidate) {
		if (!state.connections.contains(candidate)) {
			*connection_id = candidate;
			state.connections.emplace(candidate, Connection {local_id, remote_id, std::chrono::steady_clock::now()});
			return OK;
		}
	}
	*connection_id = -1;
	return QOS_ERROR_LIMIT;
}

int Disconnect(int32_t connection_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (connection_id < 0 || connection_id >= state.endpoint_limit) {
		return QOS_ERROR_ARG_INVALID;
	}
	state.connections.erase(connection_id);
	return OK;
}

int SetConnectionAttribute(int32_t connection_id, int32_t attribute_id, const void* value, int32_t size) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (connection_id < 0 || connection_id >= state.endpoint_limit || value == nullptr) {
		return QOS_ERROR_ARG_INVALID;
	}
	if ((attribute_id != CONNECTION_ATTR_MAX_BITRATE && attribute_id != CONNECTION_ATTR_BITRATE) || size != 4) {
		return QOS_ERROR_ARG_INVALID;
	}
	const int32_t requested = *static_cast<const int32_t*>(value);
	ConnectionBitrate& record = state.bitrates[static_cast<size_t>(connection_id)];
	if (attribute_id == CONNECTION_ATTR_MAX_BITRATE) {
		record.maximum = std::min(std::max(requested, record.current), BitrateCap(state));
	} else {
		record.current = QuantizeBitrate(std::min(std::max(requested, 3850), record.maximum));
	}
	return OK;
}

int GetConnectionAttribute(int32_t connection_id, int32_t attribute_id, void* value, int32_t size) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (connection_id < 0 || connection_id >= state.endpoint_limit || value == nullptr) {
		return QOS_ERROR_ARG_INVALID;
	}
	if ((attribute_id != CONNECTION_ATTR_MAX_BITRATE && attribute_id != CONNECTION_ATTR_BITRATE) || size != 4) {
		return QOS_ERROR_ARG_INVALID;
	}
	const ConnectionBitrate& record = state.bitrates[static_cast<size_t>(connection_id)];
	*static_cast<int32_t*>(value) =
	    attribute_id == CONNECTION_ATTR_MAX_BITRATE ? record.maximum : record.current;
	return OK;
}

int SetLocalEndpointAttribute(int32_t local_id, int32_t attribute_id, const void* value, int32_t size) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (value == nullptr || local_id != 0 || attribute_id < 0 || attribute_id > 3) {
		return QOS_ERROR_ARG_INVALID;
	}
	const auto found = state.locals.find(local_id);
	if (found == state.locals.end()) {
		return QOS_ERROR_ARG_INVALID;
	}
	const Endpoint& endpoint = found->second;
	if (attribute_id == 0 || attribute_id == 2) {
		if (size != 4) {
			return QOS_ERROR_ARG_INVALID;
		}
		return VoiceImpl::SetVolume(attribute_id == 0 ? endpoint.in_port : endpoint.out_port,
		                            *static_cast<const float*>(value));
	}
	if (size != 1) {
		return QOS_ERROR_ARG_INVALID;
	}
	return VoiceImpl::SetMuteFlag(attribute_id == 1 ? endpoint.in_port : endpoint.out_port,
	                              *static_cast<const uint8_t*>(value));
}

int GetLocalEndpointAttribute(int32_t local_id, int32_t attribute_id, void* value, int32_t size) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (value == nullptr || local_id != 0 || attribute_id < 0 || attribute_id > 8) {
		return QOS_ERROR_ARG_INVALID;
	}
	const auto found = state.locals.find(local_id);
	if (found == state.locals.end()) {
		return QOS_ERROR_ARG_INVALID;
	}
	const Endpoint& endpoint = found->second;
	switch (attribute_id) {
		case 0:
			if (size != 4) return QOS_ERROR_ARG_INVALID;
			return VoiceImpl::GetVolume(endpoint.in_port, static_cast<float*>(value));
		case 1:
			if (size != 1) return QOS_ERROR_ARG_INVALID;
			return VoiceImpl::GetMuteFlag(endpoint.in_port, static_cast<bool*>(value));
		case 2:
			if (size != 4) return QOS_ERROR_ARG_INVALID;
			return VoiceImpl::GetVolume(endpoint.out_port, static_cast<float*>(value));
		case 3:
			if (size != 1) return QOS_ERROR_ARG_INVALID;
			return VoiceImpl::GetMuteFlag(endpoint.out_port, static_cast<bool*>(value));
		case 5:
			if (size != 1) return QOS_ERROR_ARG_INVALID;
			return VoiceImpl::GetPortAttr(endpoint.in_port, 1001, value, size);
		case 6:
			if (size != 4) return QOS_ERROR_ARG_INVALID;
			return VoiceImpl::GetPortAttr(endpoint.in_port, 1002, value, size);
		case 8:
			if (size != 2) return QOS_ERROR_ARG_INVALID;
			return VoiceImpl::GetPortAttr(endpoint.out_port, 1003, value, size);
		default: return QOS_ERROR_ARG_INVALID;
	}
}

int SetRemoteEndpointAttribute(int32_t remote_id, int32_t attribute_id, const void* value, int32_t size) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (remote_id < 0 || remote_id >= state.endpoint_limit || value == nullptr || attribute_id != 7 ||
	    size != 1) {
		return QOS_ERROR_ARG_INVALID;
	}
	const auto found = state.remotes.find(remote_id);
	if (found == state.remotes.end()) {
		return QOS_ERROR_ARG_INVALID;
	}
	return VoiceImpl::SetMuteFlag(found->second.in_port, *static_cast<const uint8_t*>(value));
}

int GetRemoteEndpointAttribute(int32_t remote_id, int32_t attribute_id, void* value, int32_t size) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (remote_id < 0 || remote_id >= state.endpoint_limit || value == nullptr || attribute_id != 7 ||
	    size != 1) {
		return QOS_ERROR_ARG_INVALID;
	}
	const auto found = state.remotes.find(remote_id);
	if (found == state.remotes.end()) {
		return QOS_ERROR_ARG_INVALID;
	}
	return VoiceImpl::GetMuteFlag(found->second.in_port, static_cast<bool*>(value));
}

int GetLocalEndpoint(int32_t connection_id, int32_t* local_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (local_id == nullptr || connection_id < 0 || connection_id >= state.endpoint_limit) {
		return QOS_ERROR_ARG_INVALID;
	}
	const auto it = state.connections.find(connection_id);
	*local_id         = it == state.connections.end() ? -1 : it->second.local;
	return OK;
}

int GetRemoteEndpoint(int32_t connection_id, int32_t* remote_id) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (remote_id == nullptr || connection_id < 0 || connection_id >= state.endpoint_limit) {
		return QOS_ERROR_ARG_INVALID;
	}
	const auto it = state.connections.find(connection_id);
	*remote_id        = it == state.connections.end() ? -1 : it->second.remote;
	return OK;
}

int ReadPacket(int32_t connection_id, void* buffer, uint32_t* size) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	state.packet_traffic = true;
	if (buffer == nullptr || size == nullptr) {
		return QOS_ERROR_ARG_INVALID;
	}
	const auto found = state.connections.find(connection_id);
	if (found == state.connections.end()) {
		return QOS_ERROR_ARG_INVALID;
	}
	found->second.reset_time = std::chrono::steady_clock::now();
	*size                   = 0;
	return OK;
}

int WritePacket(int32_t connection_id, const void* buffer, uint32_t* size) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	state.packet_traffic = true;
	if (buffer == nullptr || size == nullptr) {
		return QOS_ERROR_ARG_INVALID;
	}
	const auto found = state.connections.find(connection_id);
	if (found == state.connections.end()) {
		return QOS_ERROR_ARG_INVALID;
	}
	found->second.reset_time = std::chrono::steady_clock::now();
	return OK;
}

int GetStatus(int32_t connection_id, int32_t status_id, void* value, int32_t size) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (connection_id < 0 || connection_id >= state.endpoint_limit || value == nullptr) {
		return QOS_ERROR_ARG_INVALID;
	}
	if (status_id < 0 || status_id > 4 || size != 4) {
		return QOS_ERROR_ARG_INVALID;
	}
	if (status_id == 2) {
		*static_cast<int32_t*>(value) = BitrateCap(state);
		return OK;
	}
	if (status_id == 3) {
		*static_cast<float*>(value) = 0.0f;
		return OK;
	}
	const auto found = state.connections.find(connection_id);
	if (found == state.connections.end()) {
		return QOS_ERROR_ARG_INVALID;
	}
	if (status_id != 4) {
		*static_cast<int32_t*>(value) = BitrateCap(state);
		return OK;
	}
	const float elapsed =
	    std::chrono::duration<float>(std::chrono::steady_clock::now() - found->second.reset_time).count();
	*static_cast<int32_t*>(value) = elapsed > STATUS_TIMEOUT_SECONDS ? 0 : 1;
	return OK;
}

int DebugGetStatus(int32_t connection_id, int32_t status_id, void* value, int32_t size) {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	if (connection_id < 0 || connection_id >= state.endpoint_limit || value == nullptr) {
		return QOS_ERROR_ARG_INVALID;
	}
	if (status_id < 200 || status_id > 210 || size != 4) {
		return QOS_ERROR_ARG_INVALID;
	}
	*static_cast<float*>(value) = status_id == 210 ? 1.0f : 0.0f;
	return OK;
}

int SetMode() {
	return OK;
}

int EnableChat() {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	return QOS_ERROR_INTERNAL;
}

int DisableChat() {
	auto& state = Get();
	Common::LockGuard lock(state.mutex);

	if (!state.initialized) {
		return QOS_ERROR_NOT_INIT;
	}
	return QOS_ERROR_INTERNAL;
}

} // namespace VoiceQoSImpl

static int KYTY_SYSV_ABI VoiceQoSInit(void* mem_block, uint32_t mem_size, int32_t app_type) {
	PRINT_NAME();
	return VoiceQoSImpl::Initialize(mem_block, mem_size, app_type);
}

static int KYTY_SYSV_ABI VoiceQoSInitHQ(void* mem_block, uint32_t mem_size, int32_t app_type) {
	PRINT_NAME();
	return VoiceQoSImpl::Initialize(mem_block, mem_size, app_type);
}

static int KYTY_SYSV_ABI VoiceQoSEnd() {
	PRINT_NAME();
	return VoiceQoSImpl::End();
}

static int KYTY_SYSV_ABI VoiceQoSTerminate() {
	PRINT_NAME();
	return VoiceQoSImpl::Terminate();
}

static int KYTY_SYSV_ABI VoiceQoSSetMode() {
	PRINT_NAME();
	return VoiceQoSImpl::SetMode();
}

static int KYTY_SYSV_ABI VoiceQoSCreateLocalEndpoint(int32_t* local_id, int32_t user_id, int32_t device_in_id,
                                                     int32_t device_out_id) {
	PRINT_NAME();
	return VoiceQoSImpl::CreateLocalEndpoint(local_id, user_id, device_in_id, device_out_id);
}

static int KYTY_SYSV_ABI VoiceQoSDeleteLocalEndpoint(int32_t local_id) {
	PRINT_NAME();
	return VoiceQoSImpl::DeleteLocalEndpoint(local_id);
}

static int KYTY_SYSV_ABI VoiceQoSCreateRemoteEndpoint(int32_t* remote_id) {
	PRINT_NAME();
	return VoiceQoSImpl::CreateRemoteEndpoint(remote_id);
}

static int KYTY_SYSV_ABI VoiceQoSDeleteRemoteEndpoint(int32_t remote_id) {
	PRINT_NAME();
	return VoiceQoSImpl::DeleteRemoteEndpoint(remote_id);
}

static int KYTY_SYSV_ABI VoiceQoSConnect(int32_t* connection_id, int32_t local_id, int32_t remote_id) {
	PRINT_NAME();
	return VoiceQoSImpl::Connect(connection_id, local_id, remote_id);
}

static int KYTY_SYSV_ABI VoiceQoSDisconnect(int32_t connection_id) {
	PRINT_NAME();
	return VoiceQoSImpl::Disconnect(connection_id);
}

static int KYTY_SYSV_ABI VoiceQoSSetConnectionAttribute(int32_t connection_id, int32_t attribute_id,
                                                        const void* value, int32_t size) {
	PRINT_NAME();
	return VoiceQoSImpl::SetConnectionAttribute(connection_id, attribute_id, value, size);
}

static int KYTY_SYSV_ABI VoiceQoSGetConnectionAttribute(int32_t connection_id, int32_t attribute_id, void* value,
                                                        int32_t size) {
	PRINT_NAME();
	return VoiceQoSImpl::GetConnectionAttribute(connection_id, attribute_id, value, size);
}

static int KYTY_SYSV_ABI VoiceQoSSetLocalEndpointAttribute(int32_t local_id, int32_t attribute_id,
                                                           const void* value, int32_t size) {
	PRINT_NAME();
	return VoiceQoSImpl::SetLocalEndpointAttribute(local_id, attribute_id, value, size);
}

static int KYTY_SYSV_ABI VoiceQoSGetLocalEndpointAttribute(int32_t local_id, int32_t attribute_id, void* value,
                                                           int32_t size) {
	PRINT_NAME();
	return VoiceQoSImpl::GetLocalEndpointAttribute(local_id, attribute_id, value, size);
}

static int KYTY_SYSV_ABI VoiceQoSSetRemoteEndpointAttribute(int32_t remote_id, int32_t attribute_id,
                                                            const void* value, int32_t size) {
	PRINT_NAME();
	return VoiceQoSImpl::SetRemoteEndpointAttribute(remote_id, attribute_id, value, size);
}

static int KYTY_SYSV_ABI VoiceQoSGetRemoteEndpointAttribute(int32_t remote_id, int32_t attribute_id, void* value,
                                                            int32_t size) {
	PRINT_NAME();
	return VoiceQoSImpl::GetRemoteEndpointAttribute(remote_id, attribute_id, value, size);
}

static int KYTY_SYSV_ABI VoiceQoSGetLocalEndpoint(int32_t connection_id, int32_t* local_id) {
	PRINT_NAME();
	return VoiceQoSImpl::GetLocalEndpoint(connection_id, local_id);
}

static int KYTY_SYSV_ABI VoiceQoSGetRemoteEndpoint(int32_t connection_id, int32_t* remote_id) {
	PRINT_NAME();
	return VoiceQoSImpl::GetRemoteEndpoint(connection_id, remote_id);
}

static int KYTY_SYSV_ABI VoiceQoSReadPacket(int32_t connection_id, void* buffer, uint32_t* size) {
	PRINT_NAME();
	return VoiceQoSImpl::ReadPacket(connection_id, buffer, size);
}

static int KYTY_SYSV_ABI VoiceQoSWritePacket(int32_t connection_id, const void* buffer, uint32_t* size) {
	PRINT_NAME();
	return VoiceQoSImpl::WritePacket(connection_id, buffer, size);
}

static int KYTY_SYSV_ABI VoiceQoSGetStatus(int32_t connection_id, int32_t status_id, void* value, int32_t size) {
	PRINT_NAME();
	return VoiceQoSImpl::GetStatus(connection_id, status_id, value, size);
}

static int KYTY_SYSV_ABI VoiceQoSDebugGetStatus(int32_t connection_id, int32_t status_id, void* value,
                                                int32_t size) {
	PRINT_NAME();
	return VoiceQoSImpl::DebugGetStatus(connection_id, status_id, value, size);
}

static int KYTY_SYSV_ABI VoiceQoSEnableChat() {
	PRINT_NAME();
	return VoiceQoSImpl::EnableChat();
}

static int KYTY_SYSV_ABI VoiceQoSDisableChat() {
	PRINT_NAME();
	return VoiceQoSImpl::DisableChat();
}

LIB_DEFINE(InitVoice_1_VoiceQoS) {
	LIB_FUNC("U8IfNl6-Css", VoiceQoSInit);
	LIB_FUNC("RY0c7tYVBiw", VoiceQoSInitHQ);
	LIB_FUNC("ATRGkmbolVM", VoiceQoSEnd);
	LIB_FUNC("FuXenJLkk-c", VoiceQoSTerminate);
	LIB_FUNC("+0lOiPZjnBI", VoiceQoSSetMode);
	LIB_FUNC("lvNClhNHzxI", VoiceQoSCreateLocalEndpoint);
	LIB_FUNC("kE0kdvcHTiY", VoiceQoSDeleteLocalEndpoint);
	LIB_FUNC("iqQQW2cBmWU", VoiceQoSCreateRemoteEndpoint);
	LIB_FUNC("H4zqFaDhHW4", VoiceQoSDeleteRemoteEndpoint);
	LIB_FUNC("kLU6hhXsa2A", VoiceQoSConnect);
	LIB_FUNC("j9Xt85krooc", VoiceQoSDisconnect);
	LIB_FUNC("KCGOxg8iX7s", VoiceQoSSetConnectionAttribute);
	LIB_FUNC("XmvdN3atbXY", VoiceQoSGetConnectionAttribute);
	LIB_FUNC("F7wS7FbfumQ", VoiceQoSSetLocalEndpointAttribute);
	LIB_FUNC("eZu2RP0Ma3w", VoiceQoSGetLocalEndpointAttribute);
	LIB_FUNC("cpC-zyHoMik", VoiceQoSSetRemoteEndpointAttribute);
	LIB_FUNC("3vmrvQ4rvgs", VoiceQoSGetRemoteEndpointAttribute);
	LIB_FUNC("XPC8EyEuvyk", VoiceQoSGetLocalEndpoint);
	LIB_FUNC("9tfy4+aDxrM", VoiceQoSGetRemoteEndpoint);
	LIB_FUNC("PWokFqab5q4", VoiceQoSReadPacket);
	LIB_FUNC("SpxLratrO1Q", VoiceQoSWritePacket);
	LIB_FUNC("Trpt2QBZHCI", VoiceQoSGetStatus);
	LIB_FUNC("D7P8dL0ZKsI", VoiceQoSDebugGetStatus);
	LIB_FUNC("2lOJJzw1t5o", VoiceQoSEnableChat);
	LIB_FUNC("8-voJZab+0E", VoiceQoSDisableChat);
}

} // namespace LibVoiceQoS

namespace LibVoiceCommand {

LIB_NAME("VoiceCommand", "VoiceCommand");

// libSceVoiceCommand is not implemented by any reference emulator (AnyPS5 ships
// every export as NotImplemented, prosper and shadPS4 have no module). The
// signatures and return values are unmeasured, so every export is a stub that
// reports success; recognition simply never produces results.

static int KYTY_SYSV_ABI VoiceCommandOk() {
	PRINT_NAME();
	return OK;
}

LIB_DEFINE(InitVoice_1_VoiceCommand) {
	LIB_FUNC("AU4ccSFPdRk", VoiceCommandOk); // sceVoiceCommandInit
	LIB_FUNC("IznKH3-bLGU", VoiceCommandOk); // sceVoiceCommandProcess
	LIB_FUNC("p1vaR+9Bg4A", VoiceCommandOk); // sceVoiceCommandStartRecognize
	LIB_FUNC("HPpY2GFnXDM", VoiceCommandOk); // sceVoiceCommandStopRecognize
	LIB_FUNC("jyuhGIPukWE", VoiceCommandOk); // sceVoiceCommandCreateMainDictionary
	LIB_FUNC("un4VelyCdVk", VoiceCommandOk); // sceVoiceCommandOpenMainDictionary
	LIB_FUNC("utD9pfvxzZw", VoiceCommandOk); // sceVoiceCommandOpenMainDictionary_internal
	LIB_FUNC("oZL16fv8G-s", VoiceCommandOk); // sceVoiceCommandClosePort
	LIB_FUNC("NuHwoyB91mw", VoiceCommandOk); // sceVoiceCommandBindSubDictionary
	LIB_FUNC("AiecX4SUYC0", VoiceCommandOk); // sceVoiceCommandSetInputID
	LIB_FUNC("HV-frFNhuIc", VoiceCommandOk); // sceVoiceCommandSetKeywordParameter
	LIB_FUNC("3Ehrqpl77Vo", VoiceCommandOk); // sceVoiceCommandGetKeywordParameter
	LIB_FUNC("6LAGc5pUVKY", VoiceCommandOk); // sceVoiceCommandGetKeywordLanguage
	LIB_FUNC("SO0IgHLQvlI", VoiceCommandOk); // sceVoiceCommandGetKeywordGroupInfo
	LIB_FUNC("RcrtCxAyjuo", VoiceCommandOk); // sceVoiceCommandClearUndefinedKeywordGroup
	LIB_FUNC("F5PbC-0P+zQ", VoiceCommandOk); // sceVoiceCommandSetUndefinedKeywordGroup
	LIB_FUNC("IP7rOtp9LDI", VoiceCommandOk); // sceVoiceCommandClearUndefinedSentence
	LIB_FUNC("gkABrrj4Up8", VoiceCommandOk); // sceVoiceCommandSetUndefinedSentence
	LIB_FUNC("IhHasj+vJqU", VoiceCommandOk); // sceVoiceCommandSetMuteSentence
	LIB_FUNC("E3PZ0O-ASg8", VoiceCommandOk); // sceVoiceCommandSetUnmuteSentence
	LIB_FUNC("BdNC20YhUWM", VoiceCommandOk); // sceVoiceCommandGetSentenceInfo
	LIB_FUNC("qIMaCJ5JKsk", VoiceCommandOk); // sceVoiceCommandGetResultDetail
	LIB_FUNC("YFAcQwqgTfs", VoiceCommandOk); // sceVoiceCommandGetKeywordPortNum
}

} // namespace LibVoiceCommand

LIB_DEFINE(InitVoice_1) {
	LibVoice::InitVoice_1_Voice(s);
	LibVoiceChat::InitVoice_1_VoiceChat(s);
	LibVoiceQoS::InitVoice_1_VoiceQoS(s);
	LibVoiceCommand::InitVoice_1_VoiceCommand(s);
}

} // namespace Libs

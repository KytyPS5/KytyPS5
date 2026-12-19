#include "common/abi.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <array>
#include <cstdint>
#include <cstring>

namespace Libs {

namespace LibVoice {

LIB_NAME("Voice", "Voice");

constexpr int VOICE_ERROR_LIBVOICE_NOT_INIT     = -2142369791; /* 0x804E0801 */
constexpr int VOICE_ERROR_LIBVOICE_INITIALIZED  = -2142369790; /* 0x804E0802 */
constexpr int VOICE_ERROR_PORT_INVALID          = -2142369788; /* 0x804E0804 */
constexpr int VOICE_ERROR_ARGUMENT_INVALID      = -2142369787; /* 0x804E0805 */
constexpr int VOICE_ERROR_TOPOLOGY              = -2142369785; /* 0x804E0807 */
constexpr int VOICE_ERROR_RESOURCE_INSUFFICIENT = -2142369784; /* 0x804E0808 */

constexpr uint32_t VOICE_PORT_MAX        = 128;
constexpr uint32_t VOICE_INVALID_PORT_ID = 0xff;

struct VoiceInitParam {
	int32_t  app_type;
	uint64_t on_event;
	void*    user_data;
	uint8_t  reserved[32 - sizeof(int32_t) - sizeof(uint64_t) - sizeof(void*)];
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

struct VoiceStartParam {
	void*    container;
	uint32_t mem_size;
	uint8_t  reserved[32 - sizeof(void*) - sizeof(uint32_t)];
};

struct VoicePort {
	bool     used       = false;
	int32_t  port_type  = -1;
	uint32_t bitrate    = 48000;
	uint16_t edge_count = 0;
	float    volume     = 1.0f;
};

static std::array<VoicePort, VOICE_PORT_MAX> g_voice_ports;
static uint32_t                              g_next_voice_port_id = 0;
static bool                                  g_voice_initialized  = false;
static bool                                  g_voice_started      = false;

static uint32_t alloc_voice_port(const VoicePortParam* param) {
	for (uint32_t i = 0; i < VOICE_PORT_MAX; i++) {
		const auto id        = g_next_voice_port_id;
		g_next_voice_port_id = (id + 1) % VOICE_PORT_MAX;

		if (!g_voice_ports[id].used) {
			auto& port     = g_voice_ports[id];
			port.used      = true;
			port.port_type = param->port_type;
			port.volume    = (param->volume > 0.0f ? param->volume : 1.0f);

			if (param->port_type == 2 && param->voice.bitrate > 0) {
				port.bitrate = static_cast<uint32_t>(param->voice.bitrate);
			}

			return id;
		}
	}

	return VOICE_INVALID_PORT_ID;
}

static VoicePort* get_voice_port(uint32_t port_id) {
	if (port_id >= VOICE_PORT_MAX || !g_voice_ports[port_id].used) {
		return nullptr;
	}

	return &g_voice_ports[port_id];
}

int KYTY_SYSV_ABI VoiceInit(VoiceInitParam* param, int32_t /*version*/) {
	PRINT_NAME();

	if (g_voice_initialized) {
		return VOICE_ERROR_LIBVOICE_INITIALIZED;
	}
	if (param == nullptr) {
		return VOICE_ERROR_ARGUMENT_INVALID;
	}

	g_voice_initialized = true;
	return 0;
}

int KYTY_SYSV_ABI VoiceSetThreadsParams(void* /*params*/) {
	PRINT_NAME();
	return 0;
}

int KYTY_SYSV_ABI VoiceCreatePort(uint32_t* port_id, const VoicePortParam* param) {
	PRINT_NAME();

	if (!g_voice_initialized) {
		return VOICE_ERROR_LIBVOICE_NOT_INIT;
	}
	if (port_id == nullptr || param == nullptr) {
		return VOICE_ERROR_ARGUMENT_INVALID;
	}

	const auto id = alloc_voice_port(param);
	if (id == VOICE_INVALID_PORT_ID) {
		return VOICE_ERROR_RESOURCE_INSUFFICIENT;
	}

	*port_id = id;
	return 0;
}

int KYTY_SYSV_ABI VoiceConnectIPortToOPort(uint32_t input_port_id, uint32_t output_port_id) {
	PRINT_NAME();

	auto* input_port  = get_voice_port(input_port_id);
	auto* output_port = get_voice_port(output_port_id);

	if (input_port != nullptr) {
		input_port->edge_count = 1;
	}
	if (output_port != nullptr) {
		output_port->edge_count = 1;
	}

	return 0;
}

int KYTY_SYSV_ABI VoiceDisconnectIPortFromOPort(uint32_t input_port_id, uint32_t output_port_id) {
	PRINT_NAME();

	auto* input_port  = get_voice_port(input_port_id);
	auto* output_port = get_voice_port(output_port_id);

	if (input_port != nullptr) {
		input_port->edge_count = 0;
	}
	if (output_port != nullptr) {
		output_port->edge_count = 0;
	}

	return 0;
}

int KYTY_SYSV_ABI VoiceDeletePort(uint32_t port_id) {
	PRINT_NAME();

	if (!g_voice_initialized) {
		return VOICE_ERROR_LIBVOICE_NOT_INIT;
	}
	if (port_id >= VOICE_PORT_MAX) {
		return VOICE_ERROR_PORT_INVALID;
	}

	auto* port = get_voice_port(port_id);
	if (port == nullptr) {
		return VOICE_ERROR_TOPOLOGY;
	}

	*port = {};
	return 0;
}

int KYTY_SYSV_ABI VoiceEnd() {
	PRINT_NAME();

	if (!g_voice_initialized) {
		return VOICE_ERROR_LIBVOICE_NOT_INIT;
	}

	g_voice_ports        = {};
	g_next_voice_port_id = 0;
	g_voice_initialized  = false;
	g_voice_started      = false;
	return 0;
}

int KYTY_SYSV_ABI VoiceStart(const VoiceStartParam* param) {
	PRINT_NAME();

	if (!g_voice_initialized) {
		return VOICE_ERROR_LIBVOICE_NOT_INIT;
	}
	if (param == nullptr || param->container == nullptr) {
		return VOICE_ERROR_ARGUMENT_INVALID;
	}

	g_voice_started = true;
	return 0;
}

int KYTY_SYSV_ABI VoiceStop() {
	PRINT_NAME();
	g_voice_started = false;
	return 0;
}

int KYTY_SYSV_ABI VoiceReadFromOPort(uint32_t /*output_port_id*/, void* data, uint32_t* size) {
	PRINT_NAME();

	if (size == nullptr) {
		return VOICE_ERROR_ARGUMENT_INVALID;
	}

	if (data != nullptr && *size != 0) {
		std::memset(data, 0, *size);
	}

	*size = 0;
	return 0;
}

int KYTY_SYSV_ABI VoiceWriteToIPort(uint32_t /*input_port_id*/, const void* /*data*/,
                                    uint32_t* size, int16_t /*frame_gaps*/) {
	PRINT_NAME();

	if (size == nullptr) {
		return VOICE_ERROR_ARGUMENT_INVALID;
	}

	return 0;
}

int KYTY_SYSV_ABI VoiceGetPortInfo(uint32_t port_id, VoicePortInfo* info) {
	PRINT_NAME();

	if (info == nullptr) {
		return VOICE_ERROR_ARGUMENT_INVALID;
	}

	const auto* port = get_voice_port(port_id);

	const auto edge = info->edge;
	std::memset(info, 0, sizeof(*info));
	info->edge       = edge;
	info->port_type  = (port != nullptr ? port->port_type : -1);
	info->state      = (g_voice_started ? 1 : 0);
	info->frame_size = 1;
	info->edge_count = (port != nullptr ? port->edge_count : 0);

	return 0;
}

int KYTY_SYSV_ABI VoiceGetPortAttr(uint32_t /*port_id*/, int32_t attr, void* value, int32_t size) {
	PRINT_NAME();

	if (value == nullptr || size <= 0) {
		return VOICE_ERROR_ARGUMENT_INVALID;
	}

	std::memset(value, 0, static_cast<size_t>(size));
	if (attr == 1001 && size >= static_cast<int32_t>(sizeof(bool))) {
		*static_cast<bool*>(value) = true;
	} else if (attr == 1003 && size >= static_cast<int32_t>(sizeof(uint16_t))) {
		*static_cast<uint16_t*>(value) = 0;
	}

	return 0;
}

int KYTY_SYSV_ABI VoiceGetBitRate(uint32_t port_id, uint32_t* bitrate) {
	PRINT_NAME();

	if (!g_voice_initialized) {
		return VOICE_ERROR_LIBVOICE_NOT_INIT;
	}
	if (port_id >= VOICE_PORT_MAX) {
		return VOICE_ERROR_PORT_INVALID;
	}
	if (bitrate == nullptr) {
		return VOICE_ERROR_ARGUMENT_INVALID;
	}

	const auto* port = get_voice_port(port_id);
	if (port == nullptr) {
		return VOICE_ERROR_TOPOLOGY;
	}

	*bitrate = port->bitrate;
	return 0;
}

int KYTY_SYSV_ABI VoiceSetVolume(uint32_t port_id, float volume) {
	PRINT_NAME();

	if (auto* port = get_voice_port(port_id); port != nullptr) {
		port->volume = volume;
	}

	return 0;
}

int KYTY_SYSV_ABI VoiceGetVolume(uint32_t port_id, float* volume) {
	PRINT_NAME();

	if (volume == nullptr) {
		return VOICE_ERROR_ARGUMENT_INVALID;
	}

	const auto* port = get_voice_port(port_id);
	*volume          = (port != nullptr ? port->volume : 1.0f);

	return 0;
}

LIB_DEFINE(InitVoice_1) {
	LIB_FUNC("9TrhuGzberQ", VoiceInit);
	LIB_FUNC("IPHvnM5+g04", VoiceInit);
	LIB_FUNC("clyKUyi3RYU", VoiceSetThreadsParams);
	LIB_FUNC("nXpje5yNpaE", VoiceCreatePort);
	LIB_FUNC("oV9GAdJ23Gw", VoiceConnectIPortToOPort);
	LIB_FUNC("ajVj3QG2um4", VoiceDisconnectIPortFromOPort);
	LIB_FUNC("b7kJI+nx2hg", VoiceDeletePort);
	LIB_FUNC("Oo0S5PH7FIQ", VoiceEnd);
	LIB_FUNC("54phPH2LZls", VoiceStart);
	LIB_FUNC("Ao2YNSA7-Qo", VoiceStop);
	LIB_FUNC("cQ6DGsQEjV4", VoiceReadFromOPort);
	LIB_FUNC("YeJl6yDlhW0", VoiceWriteToIPort);
	LIB_FUNC("CrLqDwWLoXM", VoiceGetPortInfo);
	LIB_FUNC("elcxZTEfHZM", VoiceGetPortAttr);
	LIB_FUNC("cJLufzou6bc", VoiceGetBitRate);
	LIB_FUNC("QBFoAIjJoXQ", VoiceSetVolume);
	LIB_FUNC("jjkCjneOYSs", VoiceGetVolume);
}

} // namespace LibVoice

} // namespace Libs

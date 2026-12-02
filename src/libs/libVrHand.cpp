#include "common/abi.h"
#include "common/logging/log.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <atomic>
#include <cstdint>
#include <cstring>

namespace Libs {

LIB_NAME("VrHand", "VrHand");

namespace VrHand {

constexpr int ERROR_NOT_INITIALIZED     = static_cast<int>(0x8a870001u);
constexpr int ERROR_ALREADY_INITIALIZED = static_cast<int>(0x8a870002u);
constexpr int ERROR_INVALID_ARGUMENT    = static_cast<int>(0x8a870006u);
constexpr int ERROR_NOT_SUPPORTED        = static_cast<int>(0x8a870008u);

// 0 = never initialized, 1 = initialized, 2 = started.
static std::atomic<int> g_state {0};

// SceVrHandInitializeParam (0x40 bytes); the reserved fields must be zero and the
// ranges match what the runtime accepts.
struct InitializeParam {
	uint32_t size;
	uint32_t unk04;
	uint32_t unk08;
	uint32_t pad0c;
	uint64_t unk10;
	uint32_t unk18;
	uint32_t unk1c;
	void*    work_memory;
	uint32_t memory_size;
	uint32_t memory_alignment;
	uint32_t unk30;
	uint32_t unk34;
	uint32_t unk38;
	uint8_t  unk3c;
	uint8_t  unk3d;
	uint8_t  pad3e[2];
};
static_assert(sizeof(InitializeParam) == 0x40);

struct StartParam {
	uint32_t size;
	uint32_t mode;
	uint8_t  reserved[8];
};
static_assert(sizeof(StartParam) == 0x10);

static int KYTY_SYSV_ABI Finalize() {
	g_state.store(0);
	return OK;
}

static int KYTY_SYSV_ABI GetMesh() {
	if (g_state.load() == 0) {
		return ERROR_NOT_INITIALIZED;
	}
	LOGF("\t sceVrHandGetMesh is not implemented\n");
	return ERROR_NOT_SUPPORTED;
}

static int KYTY_SYSV_ABI GetMeshSize(void* size) {
	if (g_state.load() == 0) {
		return ERROR_NOT_INITIALIZED;
	}
	if (size == nullptr) {
		return ERROR_INVALID_ARGUMENT;
	}
	// The record is 0x1a bytes: three counts plus a tail of zeros.
	std::memset(size, 0, 0x1a);
	constexpr uint32_t counts[3] = {26, 2405, 12816};
	std::memcpy(size, counts, sizeof(counts));
	return OK;
}

static int KYTY_SYSV_ABI GetResult() {
	if (g_state.load() == 0) {
		return ERROR_NOT_INITIALIZED;
	}
	LOGF("\t sceVrHandGetResult is not implemented\n");
	return ERROR_NOT_SUPPORTED;
}

static int KYTY_SYSV_ABI Initialize(const InitializeParam* param) {
	PRINT_NAME();

	if (g_state.load() != 0) {
		return ERROR_ALREADY_INITIALIZED;
	}
	if (param == nullptr || param->size != sizeof(*param) || param->unk04 != 0 ||
	    param->unk08 < 0x100 || param->unk08 > 0x2ff || param->unk10 > 0x1fff ||
	    param->unk18 > 6 || param->unk1c > 7 || param->work_memory == nullptr ||
	    param->memory_size < 0x3c00000 || param->memory_alignment < 0x10000 ||
	    param->unk30 > 1 ||
	    (param->unk34 != 0 && param->unk34 != 1 && param->unk34 != 32) || param->unk38 != 0 ||
	    param->unk3c != 0 || param->unk3d != 0) {
		return ERROR_INVALID_ARGUMENT;
	}
	g_state.store(1);
	return OK;
}

static int KYTY_SYSV_ABI QueryMemory(const void* param, void* result) {
	PRINT_NAME();

	if (param == nullptr || result == nullptr) {
		return ERROR_INVALID_ARGUMENT;
	}
	const auto* in = static_cast<const uint32_t*>(param);
	if (in[0] != 0x20) {
		return ERROR_INVALID_ARGUMENT;
	}
	// Bytes 4..0x1f of the query must be zero.
	for (size_t i = 4; i < 0x20; i += 4) {
		if (in[i / 4] != 0) {
			return ERROR_INVALID_ARGUMENT;
		}
	}
	struct MemoryInfo {
		uint32_t memory_size   = 0x3c00000;
		uint32_t alignment     = 0x10000;
		uint8_t  reserved[0x14] = {};
	};
	static_assert(sizeof(MemoryInfo) == 28);
	*static_cast<MemoryInfo*>(result) = {};
	return OK;
}

static int KYTY_SYSV_ABI Start(const StartParam* param) {
	PRINT_NAME();

	if (g_state.load() == 0) {
		return ERROR_NOT_INITIALIZED;
	}
	if (param == nullptr || param->size != sizeof(*param) || param->mode > 2) {
		return ERROR_INVALID_ARGUMENT;
	}
	g_state.store(2);
	return OK;
}

static int KYTY_SYSV_ABI Stop() {
	if (g_state.load() == 0) {
		return ERROR_NOT_INITIALIZED;
	}
	if (g_state.load() == 2) {
		g_state.store(1);
	}
	return OK;
}

} // namespace VrHand

LIB_DEFINE(InitVrHand_1) {
	PRINT_NAME_ENABLE(true);

	LIB_FUNC("-wppX82q8dk", VrHand::Finalize);
	LIB_FUNC("kqcnvHb39ls", VrHand::GetMesh);
	LIB_FUNC("HK2JUFv2RJE", VrHand::GetMeshSize);
	LIB_FUNC("lt1WXVXcyxk", VrHand::GetResult);
	LIB_FUNC("-iqDAXQlXew", VrHand::Initialize);
	LIB_FUNC("EG4LeoZJ+mY", VrHand::QueryMemory);
	LIB_FUNC("ZRe6rlaz1wY", VrHand::Start);
	LIB_FUNC("z1EUL+LMJ+8", VrHand::Stop);
}

} // namespace Libs

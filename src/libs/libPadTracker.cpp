#include "common/abi.h"
#include "common/logging/log.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <atomic>
#include <cstdint>

namespace Libs {

LIB_NAME("PadTracker", "PadTracker");

namespace PadTracker {

constexpr int ERROR_NOT_INITIALIZED    = static_cast<int>(0x80c40001u);
constexpr int ERROR_ALREADY_INITIALIZED = static_cast<int>(0x80c40002u);
constexpr int ERROR_INVALID_ARG         = static_cast<int>(0x80c40003u);
constexpr int ERROR_HANDLE_NOT_FOUND    = static_cast<int>(0x80c40004u);
constexpr uintptr_t MEMORY_ALIGNMENT    = 0x4000;
constexpr uint32_t   WORKING_MEMORY_SIZE = 0x800000;

static std::atomic<bool> g_initialized {false};

static bool ValidMemory(const void* memory) {
	return memory != nullptr &&
	       (reinterpret_cast<uintptr_t>(memory) & (MEMORY_ALIGNMENT - 1)) == 0;
}

static int KYTY_SYSV_ABI Calibrate() {
	return g_initialized.load() ? OK : ERROR_NOT_INITIALIZED;
}

static int KYTY_SYSV_ABI GetWorkingMemorySize(uint32_t* first, uint32_t* second) {
	if (first == nullptr || second == nullptr) {
		return ERROR_INVALID_ARG;
	}
	*first  = WORKING_MEMORY_SIZE;
	*second = WORKING_MEMORY_SIZE;
	return OK;
}

static int KYTY_SYSV_ABI Init(void* first_memory, void* second_memory, int32_t first,
                              int32_t second) {
	PRINT_NAME();

	if (!ValidMemory(first_memory) || !ValidMemory(second_memory) || first < 0 || first > 6 ||
	    second < 0 || second > 7) {
		return ERROR_INVALID_ARG;
	}
	return g_initialized.exchange(true) ? ERROR_ALREADY_INITIALIZED : OK;
}

static int KYTY_SYSV_ABI ReadState(int32_t handle, void* state) {
	PRINT_NAME();

	if (!g_initialized.load()) {
		return ERROR_NOT_INITIALIZED;
	}
	if (state == nullptr) {
		return ERROR_INVALID_ARG;
	}
	if (handle == 0) {
		LOGF("\t scePadTrackerReadState for handle 0 before an update\n");
	}
	return ERROR_HANDLE_NOT_FOUND;
}

static int KYTY_SYSV_ABI Term() {
	return g_initialized.exchange(false) ? OK : ERROR_NOT_INITIALIZED;
}

static int KYTY_SYSV_ABI Update() {
	if (!g_initialized.load()) {
		return ERROR_NOT_INITIALIZED;
	}
	return OK;
}

} // namespace PadTracker

LIB_DEFINE(InitPadTracker_1) {
	PRINT_NAME_ENABLE(true);

	LIB_FUNC("FN4UuY2CUz0", PadTracker::Calibrate);
	LIB_FUNC("8bK-4Vxjr8E", PadTracker::GetWorkingMemorySize);
	LIB_FUNC("G1-RyPlIrIY", PadTracker::Init);
	LIB_FUNC("PqlxOq+k02o", PadTracker::ReadState);
	LIB_FUNC("Ci0PqEOATeQ", PadTracker::Term);
	LIB_FUNC("cri6g3qvCtc", PadTracker::Update);
}

} // namespace Libs

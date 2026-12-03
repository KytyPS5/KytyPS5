#include "common/abi.h"
#include "common/logging/log.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <atomic>
#include <cstdint>

namespace Libs {

LIB_NAME("VrServiceDialog", "VrServiceDialog");

namespace VrServiceDialog {

constexpr int STATUS_NONE        = 0;
constexpr int STATUS_INITIALIZED = 1;
constexpr int STATUS_RUNNING     = 2;
constexpr int STATUS_FINISHED    = 3;

constexpr int RESULT_USER_CANCELED = 1;

constexpr int ERROR_NOT_INITIALIZED = static_cast<int>(0x80B80003u);
constexpr int ERROR_ALREADY_INITIALIZED = static_cast<int>(0x80B80004u);
constexpr int ERROR_NOT_FINISHED = static_cast<int>(0x80B80005u);
constexpr int ERROR_INVALID_STATE = static_cast<int>(0x80B80006u);
constexpr int ERROR_ARG_NULL = static_cast<int>(0x80B8000Du);

static std::atomic<int> g_status {STATUS_NONE};

static int KYTY_SYSV_ABI Initialize() {
	int expected = STATUS_NONE;
	if (!g_status.compare_exchange_strong(expected, STATUS_INITIALIZED)) {
		return ERROR_ALREADY_INITIALIZED;
	}
	return OK;
}

static int KYTY_SYSV_ABI Open(const void* param) {
	PRINT_NAME();

	// The status check and the transition to FINISHED are one atomic step so a
	// concurrent Terminate cannot be overwritten back to FINISHED.
	for (;;) {
		const int status = g_status.load();
		if (status == STATUS_NONE) {
			return ERROR_NOT_INITIALIZED;
		}
		if (status == STATUS_RUNNING) {
			return ERROR_INVALID_STATE;
		}
		if (param == nullptr) {
			return ERROR_ARG_NULL;
		}
		int expected = status;
		if (g_status.compare_exchange_strong(expected, STATUS_FINISHED)) {
			return OK;
		}
	}
}

static int KYTY_SYSV_ABI UpdateStatus() {
	return g_status.load();
}

static int KYTY_SYSV_ABI GetStatus() {
	return g_status.load();
}

static int KYTY_SYSV_ABI GetResult(int32_t* result) {
	const int status = g_status.load();
	if (status == STATUS_NONE) {
		return ERROR_NOT_INITIALIZED;
	}
	if (result == nullptr) {
		return ERROR_ARG_NULL;
	}
	if (status != STATUS_FINISHED) {
		return ERROR_NOT_FINISHED;
	}
	*result = RESULT_USER_CANCELED;
	return OK;
}

static int KYTY_SYSV_ABI Close() {
	for (;;) {
		const int status = g_status.load();
		if (status == STATUS_NONE) {
			return ERROR_NOT_INITIALIZED;
		}
		int expected = status;
		if (g_status.compare_exchange_strong(expected, STATUS_FINISHED)) {
			return OK;
		}
	}
}

static int KYTY_SYSV_ABI Terminate() {
	if (g_status.exchange(STATUS_NONE) == STATUS_NONE) {
		return ERROR_NOT_INITIALIZED;
	}
	return OK;
}

} // namespace VrServiceDialog

LIB_DEFINE(InitVrServiceDialog_1) {
	PRINT_NAME_ENABLE(true);

	LIB_FUNC("hYFXG8FWThI", VrServiceDialog::Initialize);
	LIB_FUNC("60-cjn5Dn0Q", VrServiceDialog::Open);
	LIB_FUNC("RmRtBJpoHlA", VrServiceDialog::UpdateStatus);
	LIB_FUNC("kUavKmsczkY", VrServiceDialog::GetStatus);
	LIB_FUNC("cYnBkgm8I0c", VrServiceDialog::GetResult);
	LIB_FUNC("hBH2ABP7IeY", VrServiceDialog::Close);
	LIB_FUNC("M4xKWUytNMo", VrServiceDialog::Terminate);
}

} // namespace Libs

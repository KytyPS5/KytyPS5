#include "common/abi.h"
#include "common/logging/log.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <atomic>
#include <cstdint>

namespace Libs {

LIB_NAME("HmdSetupDialog", "HmdSetupDialog");

namespace HmdSetupDialog {

// SceCommonDialog status values and errors shared by the VR setup dialogs.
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

	int status = g_status.load();
	do {
		if (status == STATUS_NONE) {
			return ERROR_NOT_INITIALIZED;
		}
		if (status == STATUS_RUNNING) {
			return ERROR_INVALID_STATE;
		}
		if (param == nullptr) {
			return ERROR_ARG_NULL;
		}
		// The parameter must at least be readable.
		static_cast<void>(*static_cast<const volatile uint8_t*>(param));
	} while (!g_status.compare_exchange_weak(status, STATUS_FINISHED));
	return OK;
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
	int status = g_status.load();
	do {
		if (status == STATUS_NONE) {
			return ERROR_NOT_INITIALIZED;
		}
	} while (!g_status.compare_exchange_weak(status, STATUS_FINISHED));
	return OK;
}

static int KYTY_SYSV_ABI Terminate() {
	if (g_status.exchange(STATUS_NONE) == STATUS_NONE) {
		return ERROR_NOT_INITIALIZED;
	}
	return OK;
}

} // namespace HmdSetupDialog

LIB_DEFINE(InitHmdSetupDialog_1) {
	PRINT_NAME_ENABLE(true);

	LIB_FUNC("NB1Y2kA2jCY", HmdSetupDialog::Initialize);
	LIB_FUNC("NNgiV4T+akU", HmdSetupDialog::Open);
	LIB_FUNC("Ud7j3+RDIBg", HmdSetupDialog::UpdateStatus);
	LIB_FUNC("J9eBpW1udl4", HmdSetupDialog::GetStatus);
	LIB_FUNC("6lVRHMV5LY0", HmdSetupDialog::GetResult);
	LIB_FUNC("nmHzU4Gh0xs", HmdSetupDialog::Close);
	LIB_FUNC("+z4OJmFreZc", HmdSetupDialog::Terminate);
}

} // namespace Libs

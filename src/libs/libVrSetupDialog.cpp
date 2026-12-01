#include "common/abi.h"
#include "common/logging/log.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <atomic>
#include <cstdint>

namespace Libs {

LIB_NAME("VrSetupDialog", "VrSetupDialog");

namespace VrSetupDialog {

constexpr int STATUS_NONE        = 0;
constexpr int STATUS_INITIALIZED = 1;
constexpr int STATUS_RUNNING     = 2;
constexpr int STATUS_FINISHED    = 3;

constexpr int RESULT_USER_CANCELED = 1;

constexpr int ERROR_NOT_INITIALIZED = static_cast<int>(0x8A7C0001u);
constexpr int ERROR_ALREADY_INITIALIZED = static_cast<int>(0x8A7C0002u);
constexpr int ERROR_INVALID_ARGUMENT = static_cast<int>(0x8A7C0003u);
constexpr int ERROR_BUSY = static_cast<int>(0x8A7C0005u);

// SceVrSetupDialogParam: size (8), two reserved bytes, 46 bytes of data.
struct Param {
	uint64_t size;
	uint8_t  reserved8;
	uint8_t  reserved9;
	uint8_t  data[46];
};
static_assert(sizeof(Param) == 56);

static std::atomic<int> g_status {STATUS_NONE};

static int KYTY_SYSV_ABI Initialize() {
	int expected = STATUS_NONE;
	if (!g_status.compare_exchange_strong(expected, STATUS_INITIALIZED)) {
		return ERROR_ALREADY_INITIALIZED;
	}
	return OK;
}

static int KYTY_SYSV_ABI Open(const Param* param) {
	PRINT_NAME();

	if (param == nullptr || param->size != sizeof(*param) || param->reserved8 != 0 ||
	    param->reserved9 != 0) {
		return ERROR_INVALID_ARGUMENT;
	}
	const int status = g_status.load();
	if (status == STATUS_NONE) {
		return ERROR_NOT_INITIALIZED;
	}
	if (status == STATUS_RUNNING) {
		return ERROR_BUSY;
	}
	g_status = STATUS_FINISHED;
	return OK;
}

static int KYTY_SYSV_ABI UpdateStatus() {
	return g_status.load();
}

static int KYTY_SYSV_ABI GetStatus() {
	return g_status.load();
}

static int KYTY_SYSV_ABI GetResult(int32_t* result) {
	if (result == nullptr) {
		return ERROR_INVALID_ARGUMENT;
	}
	const int status = g_status.load();
	if (status == STATUS_NONE) {
		return ERROR_NOT_INITIALIZED;
	}
	*result = RESULT_USER_CANCELED;
	if (status != STATUS_FINISHED) {
		return ERROR_BUSY;
	}
	return OK;
}

static int KYTY_SYSV_ABI Close() {
	if (g_status.load() == STATUS_NONE) {
		return ERROR_NOT_INITIALIZED;
	}
	if (g_status.load() == STATUS_RUNNING) {
		g_status = STATUS_FINISHED;
	}
	return OK;
}

static int KYTY_SYSV_ABI Terminate() {
	if (g_status.exchange(STATUS_NONE) == STATUS_NONE) {
		return ERROR_NOT_INITIALIZED;
	}
	return OK;
}

} // namespace VrSetupDialog

LIB_DEFINE(InitVrSetupDialog_1) {
	PRINT_NAME_ENABLE(true);

	LIB_FUNC("sTFqbfXJGG4", VrSetupDialog::Initialize);
	LIB_FUNC("loE6cNuCUtk", VrSetupDialog::Open);
	LIB_FUNC("KHfpjj9Pucg", VrSetupDialog::UpdateStatus);
	LIB_FUNC("qRUACYyUNFA", VrSetupDialog::GetStatus);
	LIB_FUNC("-umGRHNUiZU", VrSetupDialog::GetResult);
	LIB_FUNC("ZeYpKhsLfG0", VrSetupDialog::Close);
	LIB_FUNC("zdgiIPRqET4", VrSetupDialog::Terminate);
}

} // namespace Libs

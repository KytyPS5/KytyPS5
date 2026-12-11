#include "common/abi.h"
#include "common/logging/log.h"
#include "kernel/pthread.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"
#include "loader/systemContent.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace Libs {

LIB_NAME("ConvertKeycode", "ConvertKeycode");

namespace ConvertKeycode {

constexpr int CONVERT_KEYCODE_ERROR_INVALID_ADDRESS       = -2135162831; // 0x80bc0031
constexpr int CONVERT_KEYCODE_ERROR_INVALID_KEYBOARD_TYPE = -2135162851; // 0x80bc001d
constexpr int CONVERT_KEYCODE_ERROR_INVALID_USER_ID       = -2135162864; // 0x80bc0010

namespace {

#include "libConvertKeycodeData.inc"

bool Ps4Client() {
	std::string title_id;
	if (!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id)) {
		return false;
	}
	return title_id.starts_with("CUSA");
}

bool Ps4ClientOnce() {
	static const bool ps4_client = Ps4Client();
	return ps4_client;
}

uint32_t ApplicationCompiledSdkVersion() {
	uint32_t sdk_version = 0;
	LibKernel::KernelGetProsperoCompiledSdkVersion(&sdk_version);
	return sdk_version;
}

bool KeyboardTypeAvailable(uint32_t type, uint32_t sdk_version, bool ps4_client) {
	if (type >= 31 && ps4_client && sdk_version < 0x05000000) {
		return false;
	}
	if (type >= 38 && sdk_version < (ps4_client ? 0x10000000 : 0x06000000)) {
		return false;
	}
	if (type == 39 && (ps4_client || sdk_version < 0x08000000)) {
		return false;
	}
	return true;
}

} // namespace

static int KYTY_SYSV_ABI ConvertKeycodeGetImeKeyboardType(int32_t user_id, uint32_t* type) {
	PRINT_NAME();

	LOGF("\t user_id = %d\n", user_id);

	if (type == nullptr) {
		return CONVERT_KEYCODE_ERROR_INVALID_ADDRESS;
	}
	if (user_id < 0) {
		return CONVERT_KEYCODE_ERROR_INVALID_USER_ID;
	}
	*type = 0;
	return OK;
}

static int KYTY_SYSV_ABI ConvertKeycodeGetCharacter(uint16_t keycode, uint32_t state, uint32_t type,
                                                    char16_t* character) {
	PRINT_NAME();

	LOGF("\t keycode   = %" PRIu16 "\n"
	     "\t state     = 0x%08" PRIx32 "\n"
	     "\t type      = %" PRIu32 "\n"
	     "\t character = 0x%016" PRIx64 "\n",
	     keycode, state, type, reinterpret_cast<uint64_t>(character));

	if (character == nullptr) {
		return CONVERT_KEYCODE_ERROR_INVALID_ADDRESS;
	}
	if (type == 0 || type > 39) {
		return CONVERT_KEYCODE_ERROR_INVALID_KEYBOARD_TYPE;
	}
	if (!KeyboardTypeAvailable(type, ApplicationCompiledSdkVersion(), Ps4ClientOnce())) {
		return CONVERT_KEYCODE_ERROR_INVALID_KEYBOARD_TYPE;
	}

	*character = ConvertCharacter(keycode, state, type);
	return OK;
}

} // namespace ConvertKeycode

LIB_DEFINE(InitConvertKeycode_1) {
	LIB_FUNC("mUuUOWI-C+0", ConvertKeycode::ConvertKeycodeGetImeKeyboardType);
	LIB_FUNC("QjGCaJbRib4", ConvertKeycode::ConvertKeycodeGetCharacter);
}

} // namespace Libs

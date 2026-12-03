#include "common/abi.h"
#include "common/logging/log.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <cstdint>
#include <cstring>

namespace Libs {

LIB_NAME("Face", "Face");

namespace Face {

// SCE_FACE_ERROR_INVALID_ARGUMENT.
constexpr int ERROR_INVALID = static_cast<int>(0x808b0002u);

// The face SDK is not implemented; every entry point reports the error rather
// than faking a result.
static int KYTY_SYSV_ABI NotImplemented() {
	return ERROR_INVALID;
}

static int KYTY_SYSV_ABI DetectionGetDefaultParam(void* param) {
	if (param == nullptr) {
		return ERROR_INVALID;
	}
	// SceFaceDetectionParam defaults: 56 bytes of config followed by thresholds.
	const uint32_t defaults[14] = {56u,       0x3f800000u, 0x3f574bc7u, 13200u, 0u,
	                               0u,        0u,          2u,          2u,     0u,
	                               0u,        0x3f000000u, 1u,          0u};
	std::memcpy(param, defaults, sizeof(defaults));
	return OK;
}

} // namespace Face

LIB_DEFINE(InitFace_1) {
	PRINT_NAME_ENABLE(true);

	LIB_FUNC("R0lsCgrINWo", Face::NotImplemented);
	LIB_FUNC("mrF0OjeuOgw", Face::NotImplemented);
	LIB_FUNC("V1f-bRIanh4", Face::NotImplemented);
	LIB_FUNC("Go4qB43MgX8", Face::NotImplemented);
	LIB_FUNC("ibYWv3khTDw", Face::NotImplemented);
	LIB_FUNC("FTnplTtBnw8", Face::NotImplemented);
	LIB_FUNC("EMiyK-GRjA8", Face::NotImplemented);
	LIB_FUNC("lHTcSjAnKdI", Face::NotImplemented);
	LIB_FUNC("mz0+WE5XkSc", Face::NotImplemented);
	LIB_FUNC("ZyC0HzaV6VU", Face::DetectionGetDefaultParam);
	LIB_FUNC("DYdXC4Ixa4s", Face::NotImplemented);
	LIB_FUNC("j7lvkiMu1Sg", Face::NotImplemented);
	LIB_FUNC("rfnPKQVKc4A", Face::NotImplemented);
	LIB_FUNC("AsxmyXFDsiM", Face::NotImplemented);
	LIB_FUNC("kZ5Cc0KqzdI", Face::NotImplemented);
	LIB_FUNC("+0E0dyw8phY", Face::NotImplemented);
	LIB_FUNC("AfI6pPRlI34", Face::NotImplemented);
	LIB_FUNC("jCSXa2n1cXI", Face::NotImplemented);
	LIB_FUNC("iQuWNdsul1U", Face::NotImplemented);
	LIB_FUNC("pk4p3CEJflE", Face::NotImplemented);
	LIB_FUNC("+sAja0b9rZU", Face::NotImplemented);
	LIB_FUNC("37DR-ZKbsv8", Face::NotImplemented);
	LIB_FUNC("rZYoZcqqJdo", Face::NotImplemented);
	LIB_FUNC("BBM2NN4R+Xs", Face::NotImplemented);
	LIB_FUNC("uiyG1M9D8-4", Face::NotImplemented);
	LIB_FUNC("WzOBQR6MNWA", Face::NotImplemented);
	LIB_FUNC("4eUBMHs41k0", Face::NotImplemented);
	LIB_FUNC("BsmV0JLSdpg", Face::NotImplemented);
	LIB_FUNC("47S+J03eask", Face::NotImplemented);
}

} // namespace Libs

#include "common/abi.h"
#include "common/logging/log.h"
#include "libs/controller.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "libs/padData.h"
#include "loader/symbolDatabase.h"

#include <atomic>
#include <cstring>

namespace Libs {

LIB_NAME("Pad", "Pad");

static int KYTY_SYSV_ABI PadSetVibrationMode(int handle, int mode) {
	PRINT_NAME();

	LOGF("\t handle      = %d\n"
	     "\t mode        = %d\n",
	     handle, mode);

	return Controller::PadCheckHandle(handle);
}

static int KYTY_SYSV_ABI PadSetVibrationTriggerEffectWeakWhileEmbeddedMicInUse(bool enabled) {
	PRINT_NAME();

	LOGF("\t enabled = %d\n", enabled ? 1 : 0);

	return OK;
}

struct PadDeviceClassExtendedInformation {
	int32_t device_class;
	uint8_t reserved[4];
	uint8_t class_data[12];
};

struct PadDeviceClassData {
	int32_t device_class;
	bool    data_valid;
	uint8_t reserved[3];
	union {
		struct {
			float    steering_wheel_angle;
			uint16_t steering_wheel;
			uint16_t accelerator_pedal;
			uint16_t brake_pedal;
			uint16_t clutch_pedal;
			uint16_t hand_brake;
			uint8_t  gear;
			uint8_t  reserved[1];
		} steering_wheel;
		struct {
			uint8_t data_len;
			uint8_t reserved[3];
			uint8_t data[12];
		} others;
		uint8_t raw[16];
	} class_data;
};

static_assert(sizeof(PadDeviceClassData) == 24);

static int KYTY_SYSV_ABI
PadDeviceClassGetExtendedInformation(int handle, PadDeviceClassExtendedInformation* info) {
	PRINT_NAME();

	constexpr int pad_error_invalid_arg = -2137915391; /* 0x80920001 */

	if (const auto error = Controller::PadCheckHandle(handle); error != OK) {
		return error;
	}
	if (info == nullptr) {
		return pad_error_invalid_arg;
	}

	std::memset(info, 0, sizeof(*info));

	return OK;
}

static int KYTY_SYSV_ABI PadDeviceClassParseData(int handle, const Controller::PadData* data,
                                                 PadDeviceClassData* class_data) {
	PRINT_NAME();

	constexpr int pad_error_invalid_arg = -2137915391; /* 0x80920001 */

	LOGF("\t handle     = %d\n"
	     "\t data       = 0x%016" PRIx64 "\n"
	     "\t class_data = 0x%016" PRIx64 "\n",
	     handle, reinterpret_cast<uint64_t>(data), reinterpret_cast<uint64_t>(class_data));

	if (const auto error = Controller::PadCheckHandle(handle); error != OK) {
		return error;
	}
	if (data == nullptr || class_data == nullptr) {
		return pad_error_invalid_arg;
	}

	std::memset(class_data, 0, sizeof(*class_data));
	class_data->device_class = 0; // SCE_PAD_DEVICE_CLASS_STANDARD
	class_data->data_valid   = data->connected;

	if (data->device_unique_data_len > 0) {
		const auto data_len =
		    (data->device_unique_data_len > 12 ? 12 : data->device_unique_data_len);
		class_data->device_class = -1; // SCE_PAD_DEVICE_CLASS_INVALID/unsupported device payload
		class_data->class_data.others.data_len = data_len;
		std::memcpy(class_data->class_data.others.data, data->device_unique_data, data_len);
	}

	return OK;
}

static int KYTY_SYSV_ABI PadSetTiltCorrectionState(int handle, bool enabled) {
	PRINT_NAME();

	LOGF("\t handle  = %d\n"
	     "\t enabled = %d\n",
	     handle, enabled ? 1 : 0);

	return Controller::PadCheckHandle(handle);
}

// PPSA02385
static int KYTY_SYSV_ABI PadGetExtControllerInformationStub(int handle, void* info) {
	PRINT_NAME();

	LOGF("\t handle = %d\n"
	     "\t info   = 0x%016" PRIx64 "\n",
	     handle, reinterpret_cast<uint64_t>(info));

	return Controller::PadCheckHandle(handle);
}

// scePadGetControllerType: both DualSense-family pads and the Sense controllers report 2
// (SCE_PAD_CONTROLLER_TYPE_DUAL_SENSE); anything else is unknown.
static int KYTY_SYSV_ABI PadGetControllerType(int handle, int32_t* type) {
	PRINT_NAME();

	if (!Controller::PadInitialized()) {
		return Controller::PAD_ERROR_NOT_INITIALIZED;
	}
	if (type == nullptr) {
		return Controller::PAD_ERROR_INVALID_ARG;
	}
	if (Controller::PadCheckHandle(handle) != OK && Controller::PadVrCheckHandle(handle) != OK) {
		return Controller::PAD_ERROR_INVALID_HANDLE;
	}
	*type = 2;
	return OK;
}

static int KYTY_SYSV_ABI PadGetMotionTimerUnit(int handle, float* unit) {
	PRINT_NAME();

	if (!Controller::PadInitialized()) {
		return Controller::PAD_ERROR_NOT_INITIALIZED;
	}
	if (unit == nullptr) {
		return Controller::PAD_ERROR_INVALID_ARG;
	}
	if (Controller::PadCheckHandle(handle) != OK) {
		return Controller::PAD_ERROR_INVALID_HANDLE;
	}
	*unit = 0.0f;
	return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}

static std::atomic<uint8_t> g_vr_tracking_mode {0};

static int KYTY_SYSV_ABI PadSetVrTrackingMode(uint8_t mode) {
	PRINT_NAME();

	if (!Controller::PadInitialized()) {
		return Controller::PAD_ERROR_NOT_INITIALIZED;
	}
	g_vr_tracking_mode.store(mode);
	return OK;
}

static int KYTY_SYSV_ABI PadGetMotionSensorPosition(int handle, void* position) {
	PRINT_NAME();

	if (!Controller::PadInitialized()) {
		return Controller::PAD_ERROR_NOT_INITIALIZED;
	}
	if (position == nullptr) {
		return Controller::PAD_ERROR_INVALID_ARG;
	}
	if (Controller::PadCheckHandle(handle) != OK) {
		return Controller::PAD_ERROR_INVALID_HANDLE;
	}
	return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}

// The ForTracker reads serve PS Move/Aston hardware that is never present here.
static int KYTY_SYSV_ABI PadTrackerReadStub(int handle, void* data, int32_t count) {
	PRINT_NAME();

	if (!Controller::PadInitialized()) {
		return Controller::PAD_ERROR_NOT_INITIALIZED;
	}
	if (data == nullptr || count <= 0) {
		return Controller::PAD_ERROR_INVALID_ARG;
	}
	return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}

static int KYTY_SYSV_ABI PadUnknownN3kSX62fgNo(uint64_t arg0, uint64_t arg1, uint64_t arg2,
                                               uint64_t arg3, uint64_t arg4, uint64_t arg5) {
	PRINT_NAME();

	LOGF("\t argc-style args = (0x%016" PRIx64 ", 0x%016" PRIx64 ", 0x%016" PRIx64 ", 0x%016" PRIx64
	     ", 0x%016" PRIx64 ", 0x%016" PRIx64 ")\n",
	     arg0, arg1, arg2, arg3, arg4, arg5);

	if (arg0 >= 0x10000 && arg3 > 0 && arg3 <= 0x1000) {
		std::memset(reinterpret_cast<void*>(arg0), 0, static_cast<size_t>(arg3));
	}

	return OK;
}

// ---- Extended scePad export coverage ----
// Mirrors the AnyPS5 surface: global mode flags are tracked, handle-taking
// calls validate the handle, and hardware-specific subsystems (firmware
// update, virtual devices, profiles, IR, HID reports) return success or
// DEVICE_NOT_CONNECTED without side effects.

static std::atomic<bool> g_pad_particular_mode {false};

static bool PadHandleConnected(int32_t handle) {
	return Controller::PadCheckHandle(handle) == OK ||
	       Controller::PadVrCheckHandle(handle) == OK;
}

static int32_t KYTY_SYSV_ABI PadGetInfo_nid_postfix(void* p0) {
	if (p0 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		*static_cast<int32_t*>(p0) = 4; /* maxConnectCount */
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetProcessPrivilege(int32_t p0) {
	return OK;
}


static int32_t KYTY_SYSV_ABI PadSetParticularMode(bool p0) {
	g_pad_particular_mode.store(p0);
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetParticularMode() {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return g_pad_particular_mode.load() ? 1 : 0;
}


static int32_t KYTY_SYSV_ABI PadGetControllerBusType(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		*static_cast<int32_t*>(p1) = 2; /* PAD_CONNECT_TYPE_BLUETOOTH */
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetJackState(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		*static_cast<int32_t*>(p1) = 0;
		return OK;
}


static int32_t KYTY_SYSV_ABI PadIsControllerUpdateRequired(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return 0;
}


static int32_t KYTY_SYSV_ABI PadGetContainerIdInformation(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		std::memset(p1, 0, 0x2004);
		return OK;
}


static int32_t KYTY_SYSV_ABI PadReadExt(int32_t p0, void* p1, int32_t p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadGetFeatureReport(int32_t p0, uint8_t p1, void* p2, size_t p3) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadSetFeatureReport(int32_t p0, uint8_t p1, const void* p2, size_t p3) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadOutputReport(int32_t p0, uint8_t p1, const void* p2, uint64_t p3) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadSetConnection(int32_t p0, bool p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadIsSupportedAudioFunction(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return 0;
}


static int32_t KYTY_SYSV_ABI PadSetAudioOutPath(int32_t p0, int32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetVolumeGain(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetAngularVelocityBiasCorrectionState(int32_t p0, bool p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetAccessibilityControllerState(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		*static_cast<uint32_t*>(p1) = 0;
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetTriggerEffectExt(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadLastLotusButtonData(int32_t p0, uint32_t p1, void* p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadReadStateExt(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadSetExtensionReport(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadGetExtensionUnitInfo(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadEnableExtensionPort(bool p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadEnableSpecificDeviceClass(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p0 != 9) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadOpenExt2(int32_t p0, int32_t p1, const void* p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 != 0x10 || p2 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadDeviceOpen(uint64_t p0, int32_t p1, int32_t p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadGetDataInternal(uint8_t p0, void* p1) {
	if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		std::memset(p1, 0, sizeof(Controller::PadData));
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetUserColor(int32_t p0, uint32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadDisableVibration(int32_t p0, bool p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return Controller::SetVibrationDisabledForHandle(p0, p1) ? OK
		                                                       : Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadSetVibrationStrength(int32_t p0, uint32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetLightBarBaseBrightness(int32_t p0, uint32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetLightBarBlinking(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static uint64_t KYTY_SYSV_ABI PadGetIdleCount(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return 0;
}


static int32_t KYTY_SYSV_ABI PadGetControllerIdleCount(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p0 == 0 || p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		*static_cast<uint64_t*>(p1) = 0;
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetPowerSavingState(int32_t p0, uint8_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetAutoPowerOffCount(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadEnableUsbConnection(bool p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadEnableAutoDetect(bool p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadEnablePlayPauseEmulation(bool p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadDisableTrackingLedBatterySaver(bool p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetLoginUserNumber(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetCapability(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		*static_cast<uint32_t*>(p1) = 0;
		return OK;
}


static int32_t KYTY_SYSV_ABI PadShareOutputData(int32_t p0, int32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadShareOutputDataWithFunctionType(int32_t p0, int32_t p1, uint32_t p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetVersionInfo(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		// The version-info layout is not known; report the query as unavailable
		// rather than leaving the caller's buffer unchanged behind an OK.
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadDisableDataConversion(int32_t p0, bool p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetButtonRemappingInfo(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetProcessPrivilegeOfButtonRemapping(bool p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetForceIntercepted(bool p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadIsLightBarBaseBrightnessControllable(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return 0;
}


static int32_t KYTY_SYSV_ABI PadSwitchConnection(int32_t p0, uint32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadDisableTriggerEffect(int32_t p0, bool p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetTriggerEffectStrength(int32_t p0, uint32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetTriggerEffectInternalState(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		// The internal-state layout differs from PadTriggerEffectStateInformation
		// and is not known; report the query as unavailable.
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadSetUserNumber(int32_t p0, int32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadDisableTransportButtons(bool p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetLotusIrCodeSetStart(int32_t p0, uint8_t p1, uint16_t p2, size_t p3) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetLotusIrCodeSetData(int32_t p0, uint8_t p1, const void* p2, size_t p3) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetLotusIrCodeSetEnd(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetLotusIrCodeSetResult(int32_t p0, void* p1, void* p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr || p2 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		*static_cast<int32_t*>(p1) = 0;
		*static_cast<uint8_t*>(p2) = 0;
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetLotusEnableIrKey(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetLotusDisableIrKey(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetUsbDetectionState(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadUiReadState(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadUiReadStateForTuning(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetStickTriggerTuningMode(int32_t p0, uint32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetStickTuningParam(int32_t p0, uint32_t p1, const void* p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetTriggerTuningParam(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetProfileHunt(int32_t p0, int32_t p1, void* p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetProfileHunt(int32_t p0, int32_t p1, void* p2, void* p3) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadResetHunt(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetProfileInfo(int32_t p0, int32_t p1, void* p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetActiveProfileInfo(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadDisableActiveProfileChange(int32_t p0, bool p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadDisableActiveProfileChangeByDeviceId(int32_t p0, bool p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetActiveProfileSlot(int32_t p0, uint32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetSavedSettingInfo(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetSavedSettingInfo(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadParseUniqueDataLeonardo(int32_t p0, const void* p1, void* p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr || p2 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return Controller::PAD_ERROR_INVALID_HANDLE;
}


static int32_t KYTY_SYSV_ABI PadGetControllerTypeLeonardo(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		*static_cast<int32_t*>(p1) = 2; /* PAD_CONTROLLER_TYPE_DUAL_SENSE */
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetControllerTypeLeonardo(int32_t p0, int32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetProfileLeonardo(int32_t p0, int32_t p1, void* p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetProfileLeonardo(int32_t p0, int32_t p1, void* p2, void* p3) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadResetLeonardo(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetProfileEditMode(int32_t p0, bool p1, uint32_t p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetProfileEditMode(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		*static_cast<int32_t*>(p1) = 0;
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetProfileEditModeLeonardo(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return 0;
}


static int32_t KYTY_SYSV_ABI PadSetSelectButtonCustomizeMode(int32_t p0, bool p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetSelectButtonCustomizeMode(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return 0;
}


static int32_t KYTY_SYSV_ABI PadSetToggleAllReleaseLeonardo(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadEnableControllerIndicator(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadEnableProfileIndicator(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetProfileIndicatorAnimation(int32_t p0, uint8_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadIsCoPilot(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return 0;
}


static int32_t KYTY_SYSV_ABI PadSetIsCoPilot(int32_t p0, bool p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadRegisterCollaboInputMgrProcess() {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetTelemetryInfo(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetActiveTime(int32_t p0, int32_t p1, void* p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p2 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		*static_cast<uint64_t*>(p2) = 0;
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetDeviceId(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		*static_cast<int32_t*>(p1) = -1;
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetInfoByPortType(int32_t p0, void* p1) {
	if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if ((static_cast<uint32_t>(p0) & ~2u) != 0) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
	// The port-info layout is not known; report the query as unavailable
	// rather than leaving the caller's buffer unchanged behind an OK.
	return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadResetLightBarAll() {
	return OK; /* resets every open port on hardware; nothing to reset here */
}


static int32_t KYTY_SYSV_ABI PadResetLightBarAllByPortType(uint32_t p0) {
	if (p0 != 0 && p0 != 1 && p0 != 2) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
	if (!Controller::PadInitialized()) {
			return OK;
		}
	// Port type 1 is the remote-play port, which is not implemented: there is
	// nothing to reset and the standard ports must not be touched for it.
	if (p0 == 1) {
			return OK;
		}
	Controller::ResetLightBarByPortType(static_cast<int>(p0));
	return OK;
}


static int32_t KYTY_SYSV_ABI PadGetSphereRadius(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		*static_cast<float*>(p1) = 0.0f;
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static bool KYTY_SYSV_ABI PadIsValidHandle(int32_t p0, int32_t p1) {
	return Controller::PadInitialized() && PadHandleConnected(p0);
}


static bool KYTY_SYSV_ABI PadIsDS4Connected(int32_t p0) {
	return false;
}


static bool KYTY_SYSV_ABI PadIsBlasterConnected(int32_t p0) {
	return false;
}


static bool KYTY_SYSV_ABI PadIsMoveConnected(int32_t p0) {
	return false;
}


static int32_t KYTY_SYSV_ABI PadGetBluetoothAddress(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		*static_cast<uint64_t*>(p1) = 0;
		return OK;
}


static int32_t KYTY_SYSV_ABI PadIsMoveReproductionModel(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return 0;
}


static int32_t KYTY_SYSV_ABI PadGetAstonModel(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return 0;
}


static int32_t KYTY_SYSV_ABI PadMbusInit() {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadMbusTerm() {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadConnectPort(int32_t p0, int32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadDisconnectPort(int32_t p0, int32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadDisconnectDevice(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetDeviceInfo(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetProcessFocus(const void* p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadVertualDeviceAddDevice(const void* p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		*static_cast<int32_t*>(p1) = -1;
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadVirtualDeviceAddDevice(const void* p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		*static_cast<int32_t*>(p1) = -1;
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadVirtualDeviceDeleteDevice(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadVirtualDeviceInsertData(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadVirtualDeviceInsertTriggerInternalState(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadVirtualDeviceGetRemoteSetting(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadVirtualDeviceSetTriggerEffectSetting(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadVirtualDeviceDisableButtonRemapping(bool p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetShareButtonMaskForRemotePlay(uint8_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetPS4BcVibrationMode(uint8_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadSetVirtualDeviceComponentInformation(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadEnablePs4CompatibleMode(int32_t p0, bool p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetLicenseControllerInformation(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadReadHistory(int32_t p0, void* p1, uint32_t p2) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadStartRecording() {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadStopRecording() {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadRemoteControlInsertData(const void* p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadRemoteControlInsertDataForAston(const void* p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadGetFeatureReport2(int32_t p0, uint8_t p1, void* p2, size_t p3) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadSetFeatureReport2(int32_t p0, uint8_t p1, const void* p2, size_t p3) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return Controller::PAD_ERROR_DEVICE_NOT_CONNECTED;
}


static int32_t KYTY_SYSV_ABI PadSetMuteLed(int32_t p0, uint32_t p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (!PadHandleConnected(p0)) {
			return Controller::PAD_ERROR_INVALID_HANDLE;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadBondUpdateInit() {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadBondUpdateIsReady(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadBondUpdateStart(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadBondUpdateGetStatus(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadBondUpdateSendData(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadBondUpdateResetBond(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadBondUpdateGetReconnectStatus(void* p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadBondUpdateTerm() {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadControllerUpdateInit() {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadControllerUpdateIsUpdateNeeded2(int32_t p0, const void* p1, void* p2) {
	if (p1 == nullptr || p2 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		*static_cast<bool*>(p2) = false;
		return OK;
}


static int32_t KYTY_SYSV_ABI PadControllerUpdateIsReady(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadControllerUpdateStart(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadControllerUpdateGetStatus(int32_t p0, void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadControllerUpdateSendData(int32_t p0, const void* p1) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		if (p1 == nullptr) {
			return Controller::PAD_ERROR_INVALID_ARG;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadControllerUpdateResetController(int32_t p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadControllerUpdateGetReconnectStatus(void* p0) {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}


static int32_t KYTY_SYSV_ABI PadControllerUpdateTerm() {
	if (!Controller::PadInitialized()) {
			return Controller::PAD_ERROR_NOT_INITIALIZED;
		}
		return OK;
}

LIB_DEFINE(InitPad_1) {
	PRINT_NAME_ENABLE(true);

	LIB_FUNC("hv1luiJrqQM", Controller::PadInit);
	LIB_FUNC("xk0AcarP3V4", Controller::PadOpen);
	LIB_FUNC("WFIiSfXGUq8", Controller::PadOpenExt);
	LIB_FUNC("u1GRHp+oWoY", Controller::PadGetHandle);
	LIB_FUNC("AcslpN1jHR8", PadDeviceClassGetExtendedInformation);
	LIB_FUNC("IHPqcbc0zCA", PadDeviceClassParseData);
	LIB_FUNC("clVvL4ZDntw", Controller::PadSetMotionSensorState);
	LIB_FUNC("r44mAxdSG+U", Controller::PadSetAngularVelocityDeadbandState);
	LIB_FUNC("rIZnR6eSpvk", Controller::PadResetOrientation);
	LIB_FUNC("vDLMoJLde8I", PadSetTiltCorrectionState);
	LIB_FUNC("gjP9-KQzoUk", Controller::PadGetControllerInformation);
	LIB_FUNC("fCWdlnmB1Ks", Controller::PadIsRemoteController);
	LIB_FUNC("hGbf2QTBmqc", PadGetExtControllerInformationStub);
	LIB_FUNC("2JgFB2n9oUM", Controller::PadSetTriggerEffect);
	LIB_FUNC("YndgXqQVV7c", Controller::PadReadState);
	LIB_FUNC("q1cHNfGycLI", Controller::PadRead);
	LIB_FUNC("yFVnOdGxvZY", Controller::PadSetVibration);
	LIB_FUNC("W2G-yoyMF5U", PadSetVibrationMode);
	LIB_FUNC("Yq0zOH7YNOM", PadSetVibrationTriggerEffectWeakWhileEmbeddedMicInUse);
	LIB_FUNC("znaWI0gpuo8", Controller::PadGetTriggerEffectState);
	LIB_FUNC("DscD1i9HX1w", Controller::PadResetLightBar);
	LIB_FUNC("RR4novUEENY", Controller::PadSetLightBar);
	LIB_FUNC("6ncge5+l5Qs", Controller::PadClose);
	LIB_FUNC("n3kSX62fgNo", PadUnknownN3kSX62fgNo);
	LIB_FUNC("iA-DdobUen8", Controller::PadVrControllerReadState);
	LIB_FUNC("306mCg0ibh8", Controller::PadVrControllerRead);
	LIB_FUNC("TABucyiW6AQ", Controller::PadVrControllerReadCombinedState);
	LIB_FUNC("mbJHDdjhVeY", Controller::PadVrControllerGetDeviceInformation);
	LIB_FUNC("DGCwN1Lmmys", Controller::PadVrControllerSetVibration);
	LIB_FUNC("Wf6-PNCyY20", Controller::PadVrControllerSetVibrationMode);
	LIB_FUNC("6Cdc9bbjrRY", Controller::PadVrControllerSetTriggerEffect);
	LIB_FUNC("v8P+9PRqg10", Controller::PadVrControllerSetTriggerEffects);
	LIB_FUNC("AVr6AKXGc0M", Controller::PadVrControllerGetTriggerEffectStates);
	LIB_FUNC("OL2CJ2idmhk", Controller::PadVrControllerGetTriggerEffectStates);
	LIB_FUNC("1osBTRjHvrs", Controller::PadVrControllerGetPhysicalUsbConnectionStatus);
	LIB_FUNC("1Q0VRAW2fp0", PadGetControllerType);
	LIB_FUNC("iHuOWdvQVpg", Controller::PadSetLightBar);
	LIB_FUNC("jbAqAvLEP4A", Controller::PadResetOrientation);
	LIB_FUNC("2NhkFTRnXHk", PadTrackerReadStub);
	LIB_FUNC("fm1r2vv5+OU", PadTrackerReadStub);
	LIB_FUNC("GzlAH0Hy5uE", PadTrackerReadStub);
	LIB_FUNC("k4+nDV9vbT0", PadGetMotionTimerUnit);
	LIB_FUNC("--jrY4SHfm8", PadSetVrTrackingMode);
	LIB_FUNC("WPIB7zBWxVE", PadGetMotionSensorPosition);
	LIB_FUNC("V3yywdFQgd8", Controller::PadClose);
	LIB_FUNC("Yh41wm161fw", PadGetInfo_nid_postfix);
	LIB_FUNC("DmBx8K+jDWw", PadSetProcessPrivilege);
	LIB_FUNC("NKs8QDFoPTs", PadSetParticularMode);
	LIB_FUNC("KuzzQ9gAl3o", PadGetParticularMode);
	LIB_FUNC("PgTKr4Z2ghc", PadGetControllerBusType);
	LIB_FUNC("rIRZrZhay0w", PadGetJackState);
	LIB_FUNC("Rbg2nzIYoI0", PadIsControllerUpdateRequired);
	LIB_FUNC("GkUsXSS+aOM", PadGetContainerIdInformation);
	LIB_FUNC("AXHhkKfdRQI", Controller::PadInit);
	LIB_FUNC("YzkS6shDMhY", Controller::PadOpen);
	LIB_FUNC("QjwkT2Ycmew", PadReadExt);
	LIB_FUNC("PZSoY8j0Pko", PadGetFeatureReport);
	LIB_FUNC("xqgVCEflEDY", PadSetFeatureReport);
	LIB_FUNC("DrUu8cPrje8", PadOutputReport);
	LIB_FUNC("eWmUXRZmqBg", Controller::PadRead);
	LIB_FUNC("MLA06oNfF+4", PadSetConnection);
	LIB_FUNC("4nlE-SHWixI", PadIsSupportedAudioFunction);
	LIB_FUNC("Q-OHnpbqryE", PadSetAudioOutPath);
	LIB_FUNC("9xnHhwFaaHA", PadSetVolumeGain);
	LIB_FUNC("KLmYx9ij2h0", PadSetAngularVelocityBiasCorrectionState);
	LIB_FUNC("zBsgF0q8DIM", PadGetAccessibilityControllerState);
	LIB_FUNC("+kz3JZHGCB0", PadSetTriggerEffectExt);
	LIB_FUNC("F9iDGS9ddCM", PadLastLotusButtonData);
	LIB_FUNC("5Wf4q349s+Q", PadReadStateExt);
	LIB_FUNC("bsbHFI0bl5s", PadSetExtensionReport);
	LIB_FUNC("1DmZjZAuzEM", PadGetExtensionUnitInfo);
	LIB_FUNC("+cE4Jx431wc", PadEnableExtensionPort);
	LIB_FUNC("E1KEw5XMGQQ", PadEnableSpecificDeviceClass);
	LIB_FUNC("71E9e6n+2R8", PadOpenExt2);
	LIB_FUNC("d7bXuEBycDI", PadDeviceOpen);
	LIB_FUNC("Uq6LgTJEmQs", PadGetDataInternal);
	LIB_FUNC("z+GEemoTxOo", PadSetUserColor);
	LIB_FUNC("0aziJjRZxqQ", PadDisableVibration);
	LIB_FUNC("uQ7V-voEyWQ", PadSetVibrationStrength);
	LIB_FUNC("dhQXEvmrVNQ", PadSetLightBarBaseBrightness);
	LIB_FUNC("etaQhgPHDRY", PadSetLightBarBlinking);
	LIB_FUNC("kiA9bZhbnAg", PadGetIdleCount);
	LIB_FUNC("UxPKyWeAT7Y", PadGetControllerIdleCount);
	LIB_FUNC("t9cXOaJgv04", PadSetPowerSavingState);
	LIB_FUNC("ew647HuKi2Y", PadSetAutoPowerOffCount);
	LIB_FUNC("DD-KiRLBqkQ", PadEnableUsbConnection);
	LIB_FUNC("77ooWxGOIVs", PadEnableAutoDetect);
	LIB_FUNC("+poRqsdmJT8", PadEnablePlayPauseEmulation);
	LIB_FUNC("IfB5icXNVF8", PadDisableTrackingLedBatterySaver);
	LIB_FUNC("o-6Y99a8dKU", PadSetLoginUserNumber);
	LIB_FUNC("qtasqbvwgV4", PadGetCapability);
	LIB_FUNC("zFJ35q3RVnY", PadShareOutputData);
	LIB_FUNC("y4y6uo3wq-k", PadShareOutputDataWithFunctionType);
	LIB_FUNC("8BOObG94-tc", Controller::PadSetVibration);
	LIB_FUNC("QuOaoOcSOw0", PadGetVersionInfo);
	LIB_FUNC("DeEXrvtWa4E", PadDisableDataConversion);
	LIB_FUNC("MbTt1EHYCTg", PadSetButtonRemappingInfo);
	LIB_FUNC("FbxEpTRDou8", PadSetProcessPrivilegeOfButtonRemapping);
	LIB_FUNC("lrjFx4xWnY8", PadSetForceIntercepted);
	LIB_FUNC("d2Qk-i8wGak", PadIsLightBarBaseBrightnessControllable);
	LIB_FUNC("Oi7FzRWFr0Y", PadSwitchConnection);
	LIB_FUNC("OjTEJo7cfRE", PadDisableTriggerEffect);
	LIB_FUNC("S09-gTDjaiw", PadSetTriggerEffectStrength);
	LIB_FUNC("ZeJhastdP00", PadGetTriggerEffectInternalState);
	LIB_FUNC("iOqpYvGEo6A", PadSetUserNumber);
	LIB_FUNC("b+SbV3m6n6U", PadDisableTransportButtons);
	LIB_FUNC("qs0TaJZTeeY", PadSetLotusIrCodeSetStart);
	LIB_FUNC("WN23C2CcXOQ", PadSetLotusIrCodeSetData);
	LIB_FUNC("CY36SbKcUto", PadSetLotusIrCodeSetEnd);
	LIB_FUNC("hQAGkaswAAw", PadGetLotusIrCodeSetResult);
	LIB_FUNC("POf2HTFW5pw", PadSetLotusEnableIrKey);
	LIB_FUNC("b1GSjsAjNag", PadSetLotusDisableIrKey);
	LIB_FUNC("ZfvgLuRYSVI", PadGetUsbDetectionState);
	LIB_FUNC("FYqcaosYiIo", PadUiReadState);
	LIB_FUNC("u5POBjimeWg", PadUiReadStateForTuning);
	LIB_FUNC("yuC5H4Rgw+M", PadSetStickTriggerTuningMode);
	LIB_FUNC("T6pE2PKzeyI", PadSetStickTuningParam);
	LIB_FUNC("DXm13aQZAi4", PadSetTriggerTuningParam);
	LIB_FUNC("so2hkO3TU+4", PadGetProfileHunt);
	LIB_FUNC("0QlcjyFtVdE", PadSetProfileHunt);
	LIB_FUNC("cwlp9Yg3fpM", PadResetHunt);
	LIB_FUNC("6F6JbvpIo3s", PadGetProfileInfo);
	LIB_FUNC("+iEuOWkGIAI", PadGetActiveProfileInfo);
	LIB_FUNC("tf5nE4K2QqE", PadDisableActiveProfileChange);
	LIB_FUNC("LQawAdo7D+Q", PadDisableActiveProfileChangeByDeviceId);
	LIB_FUNC("3H8ZOMiF7MQ", PadSetActiveProfileSlot);
	LIB_FUNC("XDMMM6evPiI", PadGetSavedSettingInfo);
	LIB_FUNC("ri6R9q1LLG0", PadSetSavedSettingInfo);
	LIB_FUNC("d3Q+WyyvihI", PadParseUniqueDataLeonardo);
	LIB_FUNC("C+Qsy2AHkTk", PadGetControllerTypeLeonardo);
	LIB_FUNC("jhRuYx3Vqvg", PadSetControllerTypeLeonardo);
	LIB_FUNC("779akUbTS0o", PadGetProfileLeonardo);
	LIB_FUNC("T5InsNSz0PE", PadSetProfileLeonardo);
	LIB_FUNC("ALCdFMjxJc0", PadResetLeonardo);
	LIB_FUNC("bRyiCt7N-0g", PadSetProfileEditMode);
	LIB_FUNC("dZPCGxlnKQw", PadGetProfileEditMode);
	LIB_FUNC("OSUVs+5URxo", PadGetProfileEditModeLeonardo);
	LIB_FUNC("+LujDwGk-dg", PadSetSelectButtonCustomizeMode);
	LIB_FUNC("mRsShUfNfdg", PadGetSelectButtonCustomizeMode);
	LIB_FUNC("Q6JxaD5X960", PadSetToggleAllReleaseLeonardo);
	LIB_FUNC("WqhqakMfu20", PadEnableControllerIndicator);
	LIB_FUNC("quZxp0eu0xM", PadEnableProfileIndicator);
	LIB_FUNC("dSkUDt28dFc", PadSetProfileIndicatorAnimation);
	LIB_FUNC("rZiqk1bQwr4", PadIsCoPilot);
	LIB_FUNC("76EQfHq6VVM", PadSetIsCoPilot);
	LIB_FUNC("z9FKeblRpBQ", PadRegisterCollaboInputMgrProcess);
	LIB_FUNC("jBC8yC+ZnWQ", PadGetTelemetryInfo);
	LIB_FUNC("k0RJXTO3SbQ", PadGetActiveTime);
	LIB_FUNC("hDgisSGkOgw", PadGetDeviceId);
	LIB_FUNC("4x5Im8pr0-4", PadGetInfoByPortType);
	LIB_FUNC("+4c9xRLmiXQ", PadResetLightBarAll);
	LIB_FUNC("+Yp6+orqf1M", PadResetLightBarAllByPortType);
	LIB_FUNC("do-JDWX+zRs", PadGetSphereRadius);
	LIB_FUNC("pFTi-yOrVeQ", PadIsValidHandle);
	LIB_FUNC("mEC+xJKyIjQ", PadIsDS4Connected);
	LIB_FUNC("bi0WNvZ1nug", PadIsBlasterConnected);
	LIB_FUNC("4y9RNPSBsqg", PadIsMoveConnected);
	LIB_FUNC("Q66U8FdrMaw", PadGetBluetoothAddress);
	LIB_FUNC("9e56uLgk5y0", PadIsMoveReproductionModel);
	LIB_FUNC("KjONF4j6scc", PadGetAstonModel);
	LIB_FUNC("CfwUlQtCFi4", PadMbusInit);
	LIB_FUNC("s7CvzS+9ZIs", PadMbusTerm);
	LIB_FUNC("kazv1NzSB8c", PadConnectPort);
	LIB_FUNC("9ez71nWSvD0", PadDisconnectPort);
	LIB_FUNC("pnZXireDoeI", PadDisconnectDevice);
	LIB_FUNC("4rS5zG7RFaM", PadGetDeviceInfo);
	LIB_FUNC("flYYxek1wy8", PadSetProcessFocus);
	LIB_FUNC("0MB5x-ieRGI", PadVertualDeviceAddDevice);
	LIB_FUNC("N7tpsjWQ87s", PadVirtualDeviceAddDevice);
	LIB_FUNC("PFec14-UhEQ", PadVirtualDeviceDeleteDevice);
	LIB_FUNC("IWOyO5jKuZg", PadVirtualDeviceInsertData);
	LIB_FUNC("7exHuVMAMQM", PadVirtualDeviceInsertTriggerInternalState);
	LIB_FUNC("LKXfw7VJYqg", PadVirtualDeviceGetRemoteSetting);
	LIB_FUNC("MiZ2UBxeTaw", PadVirtualDeviceSetTriggerEffectSetting);
	LIB_FUNC("pjPCronWdxI", PadVirtualDeviceDisableButtonRemapping);
	LIB_FUNC("yah8Bk4TcYY", PadSetShareButtonMaskForRemotePlay);
	LIB_FUNC("B8Rwqqw5Ejw", PadSetPS4BcVibrationMode);
	LIB_FUNC("t+BxUlmGrUU", PadSetVirtualDeviceComponentInformation);
	LIB_FUNC("IXqK6fQJHwY", PadEnablePs4CompatibleMode);
	LIB_FUNC("vegw8qax5MI", PadGetLicenseControllerInformation);
	LIB_FUNC("3u4M8ck9vJM", PadReadHistory);
	LIB_FUNC("80XdmVYsNPA", PadStartRecording);
	LIB_FUNC("gAHvg6JPIic", PadStopRecording);
	LIB_FUNC("D6ovvSecedE", PadRemoteControlInsertData);
	LIB_FUNC("O7D+qHutj-s", PadRemoteControlInsertDataForAston);
	LIB_FUNC("B36fgKhpfUE", PadGetFeatureReport2);
	LIB_FUNC("PNceMgBgrIQ", PadSetFeatureReport2);
	LIB_FUNC("CEFjVO3Vk9Y", PadSetMuteLed);
	LIB_FUNC("y10xCd+u6mk", PadBondUpdateInit);
	LIB_FUNC("3y8ocYM110U", PadBondUpdateIsReady);
	LIB_FUNC("yoHXT9j4x1w", PadBondUpdateStart);
	LIB_FUNC("+95mY3OsLOI", PadBondUpdateGetStatus);
	LIB_FUNC("8hdqSrRYMdY", PadBondUpdateSendData);
	LIB_FUNC("fzzqU0N3BBk", PadBondUpdateResetBond);
	LIB_FUNC("iQkiK4Kvexk", PadBondUpdateGetReconnectStatus);
	LIB_FUNC("BYe-BCkJmGQ", PadBondUpdateTerm);
	LIB_FUNC("b8Ui49FOmp8", PadControllerUpdateInit);
	LIB_FUNC("VtPK5EOspW8", PadControllerUpdateIsUpdateNeeded2);
	LIB_FUNC("YFhNcyg2CrM", PadControllerUpdateIsReady);
	LIB_FUNC("TrqXrlUc9zU", PadControllerUpdateStart);
	LIB_FUNC("yVOMbx2EMrY", PadControllerUpdateGetStatus);
	LIB_FUNC("edT2uiZ975s", PadControllerUpdateSendData);
	LIB_FUNC("Qz310Ipt454", PadControllerUpdateResetController);
	LIB_FUNC("smJvZZWKmlM", PadControllerUpdateGetReconnectStatus);
	LIB_FUNC("7mKPgGXQzEc", PadControllerUpdateTerm);
}

namespace LibMouse {

LIB_NAME("Mouse", "Mouse");

namespace Mouse {

constexpr int MOUSE_ERROR_INVALID_ARG    = -2132869119; /* 0x80DF0001 */
constexpr int MOUSE_ERROR_INVALID_HANDLE = -2132869117; /* 0x80DF0003 */

struct MouseData {
	uint64_t timestamp;
	bool     connected;
	uint8_t  padding[3];
	uint32_t buttons;
	int32_t  x_axis;
	int32_t  y_axis;
	int32_t  wheel;
	int32_t  tilt;
	uint8_t  reserved[8];
};

static int KYTY_SYSV_ABI MouseInit() {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI MouseOpen(int user_id, int32_t type, int32_t index, const void* param) {
	PRINT_NAME();

	LOGF("\t user_id = %d\n"
	     "\t type    = %" PRId32 "\n"
	     "\t index   = %" PRId32 "\n"
	     "\t param   = 0x%016" PRIx64 "\n",
	     user_id, type, index, reinterpret_cast<uint64_t>(param));

	if (type != 0 || index < 0 || index >= 2) {
		return MOUSE_ERROR_INVALID_ARG;
	}

	return 1;
}

static int KYTY_SYSV_ABI MouseClose(int32_t handle) {
	PRINT_NAME();

	LOGF("\t handle = %" PRId32 "\n", handle);

	if (handle <= 0) {
		return MOUSE_ERROR_INVALID_HANDLE;
	}

	return OK;
}

static int KYTY_SYSV_ABI MouseRead(int32_t handle, MouseData* data, int32_t num) {
	PRINT_NAME();

	LOGF("\t handle = %" PRId32 "\n"
	     "\t data   = 0x%016" PRIx64 "\n"
	     "\t num    = %" PRId32 "\n",
	     handle, reinterpret_cast<uint64_t>(data), num);

	if (handle <= 0) {
		return MOUSE_ERROR_INVALID_HANDLE;
	}
	if (data == nullptr || num <= 0) {
		return MOUSE_ERROR_INVALID_ARG;
	}

	std::memset(data, 0, sizeof(MouseData) * static_cast<size_t>(num));

	return 0;
}

} // namespace Mouse

LIB_DEFINE(InitMouse_1) {
	LIB_FUNC("cAnT0Rw-IwU", Mouse::MouseClose);
	LIB_FUNC("Qs0wWulgl7U", Mouse::MouseInit);
	LIB_FUNC("RaqxZIf6DvE", Mouse::MouseOpen);
	LIB_FUNC("x8qnXqh-tiM", Mouse::MouseRead);
}

} // namespace LibMouse

namespace LibKeyboard {

LIB_NAME("Keyboard", "Keyboard");

namespace Keyboard {

constexpr int KEYBOARD_ERROR_INVALID_ARG    = -2133196799; /* 0x80da0001 */
constexpr int KEYBOARD_ERROR_INVALID_HANDLE = -2133196797; /* 0x80da0003 */
constexpr int KEYBOARD_MAX_KEYCODES         = 16;
constexpr int KEYBOARD_MAX_DATA_NUM         = 16;
constexpr int KEYBOARD_MAPPING_101          = 0;
constexpr int KEYBOARD_MAPPING_106          = 1;

struct KeyboardData {
	uint64_t timestamp;
	bool     intercepted;
	uint8_t  reserve1[7];
	bool     connected;
	int32_t  length;
	uint32_t led;
	uint32_t modifier_key;
	uint16_t key_code[KEYBOARD_MAX_KEYCODES];
	uint8_t  reserve2[32];
};

struct KeyboardCharData {
	bool     processed;
	int32_t  length;
	uint16_t char_code;
	uint8_t  reserve[8];
};

static int KYTY_SYSV_ABI KeyboardInit() {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI KeyboardOpen(int user_id, int32_t type, int32_t index, const void* param) {
	PRINT_NAME();

	LOGF("\t user_id = %d\n"
	     "\t type    = %" PRId32 "\n"
	     "\t index   = %" PRId32 "\n"
	     "\t param   = 0x%016" PRIx64 "\n",
	     user_id, type, index, reinterpret_cast<uint64_t>(param));

	if (type != 0 || index < 0 || index >= 2) {
		return KEYBOARD_ERROR_INVALID_ARG;
	}

	return 1;
}

static int KYTY_SYSV_ABI KeyboardClose(int32_t handle) {
	PRINT_NAME();

	LOGF("\t handle = %" PRId32 "\n", handle);

	if (handle <= 0) {
		return KEYBOARD_ERROR_INVALID_HANDLE;
	}

	return OK;
}

static int KYTY_SYSV_ABI KeyboardRead(int32_t handle, KeyboardData* data, int32_t num) {
	PRINT_NAME();

	LOGF("\t handle = %" PRId32 "\n"
	     "\t data   = 0x%016" PRIx64 "\n"
	     "\t num    = %" PRId32 "\n",
	     handle, reinterpret_cast<uint64_t>(data), num);

	if (handle <= 0) {
		return KEYBOARD_ERROR_INVALID_HANDLE;
	}
	if (data == nullptr || num <= 0 || num > KEYBOARD_MAX_DATA_NUM) {
		return KEYBOARD_ERROR_INVALID_ARG;
	}

	std::memset(data, 0, sizeof(KeyboardData) * static_cast<size_t>(num));

	return 0;
}

static int KYTY_SYSV_ABI KeyboardReadState(int32_t handle, KeyboardData* data) {
	PRINT_NAME();

	LOGF("\t handle = %" PRId32 "\n"
	     "\t data   = 0x%016" PRIx64 "\n",
	     handle, reinterpret_cast<uint64_t>(data));

	if (handle <= 0) {
		return KEYBOARD_ERROR_INVALID_HANDLE;
	}
	if (data == nullptr) {
		return KEYBOARD_ERROR_INVALID_ARG;
	}

	std::memset(data, 0, sizeof(KeyboardData));

	return 0;
}

static int KYTY_SYSV_ABI KeyboardGetKey2Char(int32_t handle, int32_t arrange, uint32_t led,
                                             uint32_t modifier_key, uint16_t key_code,
                                             KeyboardCharData* char_data) {
	PRINT_NAME();

	LOGF("\t handle       = %" PRId32 "\n"
	     "\t arrange      = %" PRId32 "\n"
	     "\t led          = %" PRIu32 "\n"
	     "\t modifier_key = %" PRIu32 "\n"
	     "\t key_code     = %" PRIu16 "\n"
	     "\t char_data    = 0x%016" PRIx64 "\n",
	     handle, arrange, led, modifier_key, key_code, reinterpret_cast<uint64_t>(char_data));

	if (handle <= 0) {
		return KEYBOARD_ERROR_INVALID_HANDLE;
	}
	if (char_data == nullptr ||
	    (arrange != KEYBOARD_MAPPING_101 && arrange != KEYBOARD_MAPPING_106)) {
		return KEYBOARD_ERROR_INVALID_ARG;
	}

	std::memset(char_data, 0, sizeof(KeyboardCharData));

	return OK;
}

} // namespace Keyboard

LIB_DEFINE(InitKeyboard_1) {
	LIB_FUNC("wadT3QBCGY0", Keyboard::KeyboardInit);
	LIB_FUNC("HJ+KnEHcaxI", Keyboard::KeyboardOpen);
	LIB_FUNC("0LWei+c7RNc", Keyboard::KeyboardClose);
	LIB_FUNC("6HpE68bzX6M", Keyboard::KeyboardReadState);
	LIB_FUNC("xybbGMCr738", Keyboard::KeyboardRead);
	LIB_FUNC("yO9JwdRhtSA", Keyboard::KeyboardGetKey2Char);
}

} // namespace LibKeyboard

} // namespace Libs

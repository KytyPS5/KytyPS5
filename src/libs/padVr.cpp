#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "graphics/presentation/vrDevice.h"
#include "kernel/pthread.h"
#include "libs/controller.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "libs/padData.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <mutex>

// Virtual headset only: the PS VR2 Sense controller ports. A headset runtime drives them when one
// is running; otherwise each hand reads its half of the first player's keyboard or gamepad.
namespace Libs::Controller {

LIB_NAME("Pad", "Pad");

constexpr int PAD_PORT_TYPE_VR_CONTROLLER_LEFT = 3;

// The buttons of each Sense controller. The left Create button is reserved for the system.
constexpr uint32_t HAND_BUTTONS[2] = {
    PAD_BUTTON_L1 | PAD_BUTTON_L2 | PAD_BUTTON_L3 | PAD_BUTTON_TRIANGLE | PAD_BUTTON_SQUARE,
    PAD_BUTTON_R1 | PAD_BUTTON_R2 | PAD_BUTTON_R3 | PAD_BUTTON_CIRCLE | PAD_BUTTON_CROSS |
        PAD_BUTTON_OPTIONS};

struct PadVrControllerData {
	uint32_t buttons;
	uint8_t  stick_x;
	uint8_t  stick_y;
	uint8_t  stick_padding[2];
	uint8_t  analog_l2;
	uint8_t  analog_r2;
	uint8_t  analog_padding[2];
	uint32_t finger_touch;
	uint8_t  analog_finger_touch[4];
	float    acceleration[3];
	float    angular_velocity[3];
	float    orientation[4];
	uint8_t  reserve1[4];
	bool     connected;
	uint8_t  connected_count;
	uint64_t timestamp;
	uint8_t  reserve2[24];
};

static_assert(sizeof(PadVrControllerData) == 104);
static_assert(offsetof(PadVrControllerData, finger_touch) == 12);
static_assert(offsetof(PadVrControllerData, acceleration) == 20);
static_assert(offsetof(PadVrControllerData, orientation) == 44);
static_assert(offsetof(PadVrControllerData, connected) == 64);
static_assert(offsetof(PadVrControllerData, timestamp) == 72);

static_assert(sizeof(PadVrControllerDeviceInformation) == 32);

static std::atomic<bool> g_open[2];
static std::atomic<bool> g_vibration_disabled[2];
// Serializes vibration requests with the disable switch so a request already
// in flight cannot restore haptics after the backend was told to stop.
static std::mutex        g_vibration_mutex;

int PadVrPortHand(int type) {
	const bool vr =
	    type == PAD_PORT_TYPE_VR_CONTROLLER_LEFT || type == PAD_PORT_TYPE_VR_CONTROLLER_LEFT + 1;
	return vr && Config::VrEnabled() && !Config::VrControllerEnabled()
	           ? type - PAD_PORT_TYPE_VR_CONTROLLER_LEFT
	           : -1;
}

int PadVrPort(int user_id, int hand, int index, bool open) {
	if (!PadInitialized()) {
		return PAD_ERROR_NOT_INITIALIZED;
	}
	const int handle = PAD_HANDLE_VR_LEFT + hand;
	if (user_id != Config::GetUserId() || index != 0) {
		return open ? PAD_ERROR_INVALID_ARG : PAD_ERROR_NO_HANDLE;
	}
	if (!open) {
		return g_open[hand].load() ? handle : PAD_ERROR_NO_HANDLE;
	}
	return g_open[hand].exchange(true) ? PAD_ERROR_ALREADY_OPENED : handle;
}

int PadVrCheckHandle(int handle) {
	const int hand = PadVrHand(handle);
	return hand >= 0 && g_open[hand].load() ? OK : PAD_ERROR_INVALID_HANDLE;
}

int PadVrClose(int handle) {
	const int hand = PadVrHand(handle);
	if (hand < 0) {
		return PAD_ERROR_INVALID_HANDLE;
	}
	std::lock_guard lock(g_vibration_mutex);
	if (!g_open[hand].exchange(false)) {
		return PAD_ERROR_INVALID_HANDLE;
	}
	// Backends that re-apply the stored amplitude every frame keep vibrating
	// after the port closes unless an explicit zero is sent. The disable flag
	// is left alone so a reopen is not silently muted.
	Vr::ActiveBackend().SetHaptics(hand, 0.0f, 1.0f);
	return OK;
}

static uint8_t ToByte(float value) {
	return static_cast<uint8_t>(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f);
}

int KYTY_SYSV_ABI PadVrControllerReadState(int handle, PadVrControllerData* data) {
	PRINT_NAME();

	const int hand = PadVrHand(handle);
	if (hand < 0) {
		return PAD_ERROR_INVALID_HANDLE;
	}
	if (data == nullptr) {
		return PAD_ERROR_INVALID_ARG;
	}
	PadData pad {};
	if (const auto error = PadReadState(handle, &pad); error != OK) {
		return error;
	}

	*data         = {};
	auto& trigger = hand == 0 ? data->analog_l2 : data->analog_r2;
	data->buttons = pad.buttons & HAND_BUTTONS[hand];
	data->stick_x = hand == 0 ? pad.left_stick_x : pad.right_stick_x;
	data->stick_y = hand == 0 ? pad.left_stick_y : pad.right_stick_y;
	trigger       = hand == 0 ? pad.analog_buttons_l2 : pad.analog_buttons_r2;
	std::memcpy(data->acceleration, &pad.acceleration_x, sizeof(data->acceleration));
	std::memcpy(data->angular_velocity, &pad.angular_velocity_x, sizeof(data->angular_velocity));
	std::memcpy(data->orientation, &pad.orientation_x, sizeof(data->orientation));
	data->connected       = pad.connected;
	data->connected_count = pad.connected_count;
	data->timestamp       = pad.timestamp;

	const auto xr = Vr::GetController(hand);
	if (xr.connected) {
		// Each mapping names both hands; HAND_BUTTONS keeps this hand's half.
		// Only the right Sense controller has an Options button.
		const uint32_t buttons = (xr.trigger > 0.5f ? PAD_BUTTON_L2 | PAD_BUTTON_R2 : 0u) |
		                         (xr.grip > 0.5f ? PAD_BUTTON_L1 | PAD_BUTTON_R1 : 0u) |
		                         (xr.stick_click ? PAD_BUTTON_L3 | PAD_BUTTON_R3 : 0u) |
		                         (xr.primary ? PAD_BUTTON_SQUARE | PAD_BUTTON_CROSS : 0u) |
		                         (xr.secondary ? PAD_BUTTON_TRIANGLE | PAD_BUTTON_CIRCLE : 0u) |
		                         (xr.menu ? PAD_BUTTON_OPTIONS : 0u);
		data->buttons          = buttons & HAND_BUTTONS[hand];
		data->stick_x          = ToByte(xr.stick_x * 0.5f + 0.5f);
		data->stick_y          = ToByte(0.5f - xr.stick_y * 0.5f);
		trigger                = ToByte(xr.trigger);
		for (int i = 0; i < 4; i++) {
			data->analog_finger_touch[i] =
			    static_cast<uint8_t>(std::clamp(xr.fingers[i + 1], 0.0f, 1.0f) * 255.0f + 0.5f);
		}
		for (int i = 0; i < 4; i++) {
			data->finger_touch |= xr.fingers[i + 1] > 0.5f ? (1u << i) : 0u;
		}
		std::memcpy(data->acceleration, xr.acceleration, sizeof(data->acceleration));
		std::memcpy(data->angular_velocity, xr.angular_velocity,
		            sizeof(data->angular_velocity));
		std::memcpy(data->orientation, xr.orientation, sizeof(data->orientation));
		data->connected       = true;
		data->connected_count = std::max<uint8_t>(data->connected_count, 1);
		data->timestamp       = xr.timestamp != 0 ? xr.timestamp : LibKernel::KernelGetProcessTime();
	}
	return OK;
}

int KYTY_SYSV_ABI PadVrControllerGetDeviceInformation(int                               handle,
                                                      PadVrControllerDeviceInformation* info) {
	PRINT_NAME();

	if (!PadInitialized()) {
		return PAD_ERROR_NOT_INITIALIZED;
	}
	if (info == nullptr) {
		return PAD_ERROR_INVALID_ARG;
	}
	PadVrControllerData data {};
	if (const auto error = PadVrControllerReadState(handle, &data); error != OK) {
		return error;
	}
	*info                 = {};
	info->connected_count = data.connected_count;
	if (data.connected) {
		info->hand_type       = PadVrHand(handle) + 1;
		info->stick_dead_zone = PAD_STICK_DEAD_ZONE;
		info->connected       = true;
	}
	return OK;
}

int KYTY_SYSV_ABI PadVrControllerSetVibrationMode(int handle, int mode) {
	PRINT_NAME();

	if (!PadInitialized()) {
		return PAD_ERROR_NOT_INITIALIZED;
	}
	// Modes 1 (advanced) to 5 (advanced and compatible2).
	if (mode < 1 || mode > 5) {
		return PAD_ERROR_INVALID_ARG;
	}
	return PadVrCheckHandle(handle);
}

// True when both handles are open and name the left and the right Sense controller, in order.
static bool PadVrHandlePair(int left_handle, int right_handle) {
	return left_handle == PAD_HANDLE_VR_LEFT && right_handle == PAD_HANDLE_VR_LEFT + 1 &&
	       g_open[0].load() && g_open[1].load();
}

int KYTY_SYSV_ABI PadVrControllerSetVibration(int handle, uint8_t intensity) {
	PRINT_NAME();

	const int hand = PadVrHand(handle);
	if (hand < 0) {
		return PAD_ERROR_INVALID_HANDLE;
	}
	// The open check runs under the vibration lock so a request already in
	// flight cannot store an amplitude after PadVrClose cleared the port.
	std::lock_guard lock(g_vibration_mutex);
	if (!g_open[hand].load()) {
		return PAD_ERROR_INVALID_HANDLE;
	}
	if (!g_vibration_disabled[hand].load()) {
		Vr::ActiveBackend().SetHaptics(hand, intensity / 255.0f, 1.0f);
	}
	return OK;
}

void PadVrSetVibrationDisabled(int hand, bool disabled) {
	if (hand < 0 || hand >= 2) {
		return;
	}
	std::lock_guard lock(g_vibration_mutex);
	g_vibration_disabled[hand].store(disabled);
	if (disabled) {
		// Backends keep applying the last amplitude every frame, so stopping
		// requires an explicit zero request.
		Vr::ActiveBackend().SetHaptics(hand, 0.0f, 1.0f);
	}
}

int KYTY_SYSV_ABI PadVrControllerRead(int handle, PadVrControllerData* data, int32_t count) {
	PRINT_NAME();

	if (count <= 0) {
		return PAD_ERROR_INVALID_ARG;
	}
	if (const auto error = PadVrControllerReadState(handle, data); error != OK) {
		return error;
	}
	for (int32_t i = 1; i < count; i++) {
		std::memcpy(data + i, data, sizeof(*data));
	}
	return OK;
}

// The combined state is the left and right controller data back to back.
int KYTY_SYSV_ABI PadVrControllerReadCombinedState(int left_handle, int right_handle,
                                                   void* state) {
	PRINT_NAME();

	if (state == nullptr) {
		return PAD_ERROR_INVALID_ARG;
	}
	if (!PadVrHandlePair(left_handle, right_handle)) {
		return PAD_ERROR_INVALID_HANDLE;
	}
	auto* out = static_cast<PadVrControllerData*>(state);
	if (const auto error = PadVrControllerReadState(left_handle, out); error != OK) {
		return error;
	}
	return PadVrControllerReadState(right_handle, out + 1);
}

int KYTY_SYSV_ABI PadVrControllerSetTriggerEffect(int handle, const void* effect) {
	PRINT_NAME();

	const int hand = PadVrHand(handle);
	if (hand < 0 || !g_open[hand].load()) {
		return PAD_ERROR_INVALID_HANDLE;
	}
	return effect != nullptr ? OK : PAD_ERROR_INVALID_ARG;
}

int KYTY_SYSV_ABI PadVrControllerGetPhysicalUsbConnectionStatus(void* status) {
	PRINT_NAME();

	if (!PadInitialized()) {
		return PAD_ERROR_NOT_INITIALIZED;
	}
	if (status == nullptr) {
		return PAD_ERROR_INVALID_ARG;
	}
	// Sense controllers only ever connect wirelessly or through the virtual backend.
	return PAD_ERROR_DEVICE_NOT_CONNECTED;
}

int KYTY_SYSV_ABI PadVrControllerSetTriggerEffects(int left_handle, int right_handle,
                                                   const PadTriggerEffectParam* param) {
	PRINT_NAME();
	LOGF("\t left_handle  = %d\n"
	     "\t right_handle = %d\n",
	     left_handle, right_handle);

	if (!PadVrHandlePair(left_handle, right_handle)) {
		return PAD_ERROR_INVALID_HANDLE;
	}
	return param != nullptr ? OK : PAD_ERROR_INVALID_ARG;
}

int KYTY_SYSV_ABI PadVrControllerGetTriggerEffectStates(int left_handle, int right_handle,
                                                        PadTriggerEffectStateInformation* info) {
	PRINT_NAME();

	if (!PadInitialized()) {
		return PAD_ERROR_NOT_INITIALIZED;
	}
	if (info == nullptr) {
		return PAD_ERROR_INVALID_ARG;
	}
	if (!PadVrHandlePair(left_handle, right_handle)) {
		return PAD_ERROR_INVALID_HANDLE;
	}
	*info = {}; // PadVrControllerSetTriggerEffects applies no effect, so both triggers are off.
	return OK;
}

} // namespace Libs::Controller

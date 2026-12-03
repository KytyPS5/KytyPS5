#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_VRDEVICE_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_VRDEVICE_H_

#include "graphics/presentation/vrInput.h"

#include <cstdint>

namespace Libs::Graphics {
class CommandBuffer;
struct VulkanImage;
} // namespace Libs::Graphics

// The internal VR device API. Guest libraries (Hmd2, VrTracker2, Pad VR ports, ...)
// read head/controller state and submit output through VrBackend so that either a
// real OpenXR headset or the built-in virtual headset can drive them.
//
// Poses use the VrPose convention: metres, right-handed, +y up, -z forward.
namespace Libs::Vr {

// Latest head state reported by the active backend.
struct VrHeadState {
	VrPose pose;          // Head pose in the tracking space.
	VrPose gaze;          // Gaze ray pose; meaningful only when gaze_valid.
	bool   gaze_valid    = false;
	bool   proximity     = false; // Headset is worn (on the user's head).
	bool   function_button = false; // PS VR2 function button (the one below the headset).
	// Eyes closed through the eye-blink binding; reported as isBlink per eye.
	bool   eyes_closed   = false;
};

struct VrDeviceInfo;

// Static headset characteristics reported to guest libraries: the interpupillary
// distance in metres and the per-eye field-of-view tangents in the order
// out, in, top, bottom (matching SceHmd2FieldOfView).
struct VrDeviceInfo {
	float ipd_m      = 0.063f;
	float fov_tan[4] = {1.4281480312f, 0.9163311720f, 1.2437491417f, 1.2437491417f};
};

// The configured PSVR2 stubs for IPD and field of view, used when the active
// backend cannot measure the real values.
[[nodiscard]] VrDeviceInfo ConfigVrDeviceInfo();

// Latest state of one Sense-style controller. Analog fields are 0..1, sticks -1..1
// with +y up. fingers[] holds the simulated finger curl per finger
// (0 = extended, 1 = fully curled); the order is thumb, index, middle, ring, pinky.
struct VrSenseState {
	bool    connected = false;
	VrPose  pose;
	float   trigger  = 0.0f;
	float   grip     = 0.0f;
	float   stick_x  = 0.0f;
	float   stick_y  = 0.0f;
	bool    stick_click = false;
	bool    primary     = false; // X on the left controller, A (Cross) on the right.
	bool    secondary   = false; // Y on the left, B (Circle) on the right.
	bool    menu        = false; // PS button / Options.
	bool    touchpad_down = false;
	float   touchpad_x   = 0.5f;
	float   touchpad_y   = 0.5f;
	float   fingers[5]   = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
	// Adaptive trigger resistance mode last set through SetTriggerResistance (0 = off).
	int     trigger_resistance = 0;
	float   acceleration[3]    = {0.0f, 0.0f, 0.0f};
	float   angular_velocity[3] = {0.0f, 0.0f, 0.0f};
	float   orientation[4]     = {0.0f, 0.0f, 0.0f, 1.0f};
	uint64_t timestamp         = 0;
};

class VrBackend {
public:
	virtual ~VrBackend() = default;

	// False while the backend has no session; callers then report "no device".
	[[nodiscard]] virtual bool IsActive() const = 0;

	[[nodiscard]] virtual VrHeadState GetHead() = 0;
	// The tracking origin in the stage space; invalid without room-scale tracking.
	[[nodiscard]] virtual VrPose GetOriginInStage() = 0;
	// hand is 0 for left, 1 for right.
	[[nodiscard]] virtual VrSenseState GetController(int hand) = 0;

	// Output side. The eye image arrives in transfer-source layout, side by side.
	virtual void SubmitEyeImage(Graphics::CommandBuffer& command,
	                            const Graphics::VulkanImage& source) {}
	// Haptic output on a controller: amplitude and frequency are normalized 0..1.
	virtual void SetHaptics(int hand, float amplitude, float frequency) {}
	// Adaptive trigger resistance mode for a controller (0 = off).
	virtual void SetTriggerResistance(int hand, int mode) {}

	// Headset characteristics; the default reports the configured PSVR2 stubs.
	[[nodiscard]] virtual VrDeviceInfo GetDeviceInfo() { return ConfigVrDeviceInfo(); }
	// Play-area boundary polygon on the floor plane, in the same tracking space
	// the head poses are reported in; the floor's height in that space is
	// whatever the backend reports, not necessarily y = 0. Returns the point
	// count; 0 means "no boundary", the caller then falls back to the
	// configured stub area.
	virtual int GetPlayAreaBoundary(float points[][3], int max_points) { return 0; }
};

// The backend guest libraries read from: the registered one (OpenXR while a session
// runs) or the built-in virtual headset.
[[nodiscard]] VrBackend& ActiveBackend();

// Overrides the active backend; nullptr restores the default selection. Used by the
// OpenXR session lifecycle and by tests.
void SetBackend(VrBackend* backend);

// Convenience wrappers over ActiveBackend() for the common queries.
[[nodiscard]] inline VrHeadState GetHead() { return ActiveBackend().GetHead(); }
[[nodiscard]] inline VrPose GetOriginInStage() { return ActiveBackend().GetOriginInStage(); }
[[nodiscard]] inline VrSenseState GetController(int hand) {
	return ActiveBackend().GetController(hand);
}

// Raw input events forwarded by the window layer; the virtual backend consumes them.
// which is the SDL_MouseID of the mouse, key_code an SDL_Keycode.
void InputKey(int key_code, bool down);
void InputPadButton(int sdl_button, bool down);
void InputMouseMotion(int which, float delta_x, float delta_y);
void InputMouseButton(int which, uint8_t button, bool down);
void InputMouseWheel(int which, float delta_x, float delta_y);
// A mouse device went away; the virtual backend drops its held-button state.
void InputMouseRemoved(int which);

// True when the virtual headset backend exists and is enabled (--vr without a
// real headset session). Guest libraries use it to decide between "no device"
// and emulated device responses.
[[nodiscard]] bool VirtualHeadsetEnabled();

// The eye-close state driven by the virtual headset's "VrEye:Blink" binding.
// The OpenXR backend reads it too: the blink key is a host input, not an
// OpenXR action.
[[nodiscard]] bool VirtualEyeClosed();

// Device info of the active backend: runtime-measured values when available,
// the configured stubs otherwise.
[[nodiscard]] VrDeviceInfo ActiveDeviceInfo();
// Play-area boundary of the active backend, or the configured fallback
// rectangle (vr_play_area_*) when the runtime has no stage bounds.
int PlayAreaBoundary(float points[][3], int max_points);

} // namespace Libs::Vr

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_VRDEVICE_H_

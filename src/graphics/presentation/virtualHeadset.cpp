#include "graphics/presentation/vrDevice.h"

#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "kernel/pthread.h"
#include "libs/controller.h"
#include "libs/padData.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

// The virtual PS VR2: a software headset driven by the mouse, the keyboard and a
// gamepad. A state machine selects which entity the mouse controls: CAMERA moves
// the head, LEFT_HAND and RIGHT_HAND move a Sense controller and LIFTED holds both
// controllers up for inspection. Arrow keys cycle the modes (rebindable through
// "VrMode:*" keymap entries).
//
// Hands are stored as offsets in head space and composed with the head pose on
// every query, so they stay glued to the head: rotating or moving the head in
// CAMERA mode carries both controllers with it, and switching modes never loses
// the hand positions.
//
// With --vr-2-mice a second physical mouse drives the other hand directly: the
// first mouse owns the left controller and the second the right one.
//
// Controls can be rebound through "Vr*" keymap entries, e.g.
//   VrLeft:Trigger=Z   VrRight:Primary=Mouse:Left   VrHead:FunctionButton=F13
// The defaults are listed in DEFAULT_BINDINGS below.
namespace Libs::Vr {

namespace {

constexpr float    DEFAULT_SENSITIVITY = 0.002f; // Radians per mouse pixel.
constexpr float    POSITION_SPEED     = 0.004f; // Metres per wheel notch.
constexpr float    HEIGHT_SPEED       = 0.003f;
constexpr uint64_t RAMP_UP_MS         = 80;
constexpr uint64_t RAMP_DOWN_MS       = 60;
constexpr float    EYE_HEIGHT         = 1.6f;

enum class Mode : uint8_t { Camera, LeftHand, RightHand, Lifted };

const char* ModeName(Mode mode) {
	switch (mode) {
		case Mode::Camera: return "camera";
		case Mode::LeftHand: return "left hand";
		case Mode::RightHand: return "right hand";
		case Mode::Lifted: return "lifted";
	}
	return "?";
}

// A digital source ramped to an analog value, like a real trigger pull. The
// ramp advances by a fixed step per poll measured from the last step, so a
// target that changes every frame still moves smoothly towards it.
struct Ramp {
	float    target  = 0.0f;
	float    value   = 0.0f;
	uint64_t last_ms = 0;
	bool     started = false;
};

struct Entity {
	// Orientation as yaw/pitch/roll in radians; position in metres.
	float yaw = 0.0f, pitch = 0.0f, roll = 0.0f;
	float x = 0.0f, y = 0.0f, z = 0.0f;
	int   trigger_resistance = 0;

	Ramp trigger, grip;

	// Transient per-poll inputs, rewritten by ApplyPad each query and OR-ed with
	// the persistent mouse-button state and the key bindings.
	bool  pad_primary = false, pad_secondary = false, pad_menu = false;
	bool  pad_stick_click = false, pad_touchpad = false, pad_grip = false;
	float pad_stick_x = 0.0f, pad_stick_y = 0.0f;
	float pad_trigger = 0.0f;
	// IMU provided by the gamepad; used while a pad is connected.
	bool  imu_external = false;
	float pad_accel[3]     = {0.0f, 9.81f, 0.0f};
	float pad_gyro[3]      = {0.0f, 0.0f, 0.0f};
	float pad_orientation[4] = {0.0f, 0.0f, 0.0f, 1.0f};

	// Mouse-driven IMU integration state.
	float  vel[3]          = {0.0f, 0.0f, 0.0f};
	VrPose last_pose;
	float  imu_quat[4] = {0.0f, 0.0f, 0.0f, 1.0f};
	uint64_t last_ms = 0;
	float    gyro[3]        = {0.0f, 0.0f, 0.0f};
	float    accel[3]       = {0.0f, 9.81f, 0.0f};

	// Persistent button state written by mouse events for the selected hand.
	struct UiButtons {
		bool primary = false, secondary = false, grip = false;
	};
	UiButtons ui {};

	float fingers[5]        = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
};

struct VirtualState {
	Mode  mode = Mode::Camera;
	float sensitivity = DEFAULT_SENSITIVITY;

	Entity head;
	Entity hands[2];

	// Gamepad snapshots of every player, refreshed on demand.
	Controller::PadData pads[Config::MAX_PLAYERS] {};
	bool                 pad_valid[Config::MAX_PLAYERS] = {};
	uint64_t             pad_stamp_ms = 0;

	// Edge detection for the mode-switch bindings, refreshed on every head poll.
	static constexpr int MODE_BINDS = 7; // Next, Prev, Recenter, Camera, LHand, RHand, Lifted
	bool     mode_was[MODE_BINDS] = {};
	uint64_t camera_down_ms       = 0;
	bool     camera_recentered    = false;
	bool     headset_worn         = true;
	bool     headset_toggle_was   = false;
	bool     stick_to_vr          = false;
	bool     stick_toggle_was     = false;
	uint64_t look_stamp_ms        = 0;

	std::mutex mutex;
	bool       ready = false;
	float      haptic_level[2] = {0.0f, 0.0f};
	float      haptic_frequency[2] = {0.0f, 0.0f};
};

VirtualState g;

// ---- math helpers -----------------------------------------------------------

float Clamp(float v, float lo, float hi) { return std::clamp(v, lo, hi); }

void EulerToQuat(float yaw, float pitch, float roll, float q[4]) {
	const float cy = std::cos(yaw * 0.5f),   sy = std::sin(yaw * 0.5f);
	const float cp = std::cos(pitch * 0.5f), sp = std::sin(pitch * 0.5f);
	const float cr = std::cos(roll * 0.5f),  sr = std::sin(roll * 0.5f);
	// q = qy * qx * qz
	q[0] = sy * cp * sr + cy * sp * cr;
	q[1] = sy * cp * cr - cy * sp * sr;
	q[2] = cy * cp * sr - sy * sp * cr;
	q[3] = cy * cp * cr + sy * sp * sr;
}

VrPose MakePose(const Entity& e) {
	VrPose pose {};
	pose.valid = true;
	EulerToQuat(e.yaw, e.pitch, e.roll, pose.orientation);
	pose.position[0] = e.x;
	pose.position[1] = e.y;
	pose.position[2] = e.z;
	return pose;
}

// Rotates a vector by a quaternion (x,y,z,w).
void RotateVec(const float q[4], float v[3]) {
	const float tx = 2.0f * (q[1] * v[2] - q[2] * v[1]);
	const float ty = 2.0f * (q[2] * v[0] - q[0] * v[2]);
	const float tz = 2.0f * (q[0] * v[1] - q[1] * v[0]);
	v[0] += q[3] * tx + q[1] * tz - q[2] * ty;
	v[1] += q[3] * ty + q[2] * tx - q[0] * tz;
	v[2] += q[3] * tz + q[0] * ty - q[1] * tx;
}

// Rotates a vector by the inverse of a unit quaternion.
void RotateVecInverse(const float q[4], float v[3]) {
	const float inv[4] = {-q[0], -q[1], -q[2], q[3]};
	RotateVec(inv, v);
}

// Hands are stored as offsets in head space so they stay glued to the head:
// the world pose is the head pose composed with the offset. The offset
// position is expressed in the head's local frame (unrotated) and its
// orientation is a yaw/pitch/roll applied before the head's own rotation.
VrPose ComposePose(const Entity& head, const Entity& off) {
	VrPose pose {};
	pose.valid = true;
	float   qh[4], qo[4], q[4];
	EulerToQuat(head.yaw, head.pitch, head.roll, qh);
	EulerToQuat(off.yaw, off.pitch, off.roll, qo);
	// q = qh * qo (Hamilton product, x,y,z,w).
	q[0] = qh[3] * qo[0] + qh[0] * qo[3] + qh[1] * qo[2] - qh[2] * qo[1];
	q[1] = qh[3] * qo[1] - qh[0] * qo[2] + qh[1] * qo[3] + qh[2] * qo[0];
	q[2] = qh[3] * qo[2] + qh[0] * qo[1] - qh[1] * qo[0] + qh[2] * qo[3];
	q[3] = qh[3] * qo[3] - qh[0] * qo[0] - qh[1] * qo[1] - qh[2] * qo[2];
	std::memcpy(pose.orientation, q, sizeof(q));
	float p[3] = {off.x, off.y, off.z};
	RotateVec(qh, p);
	pose.position[0] = head.x + p[0];
	pose.position[1] = head.y + p[1];
	pose.position[2] = head.z + p[2];
	return pose;
}

// World pose of an entity: the head is already in world space, hands are
// head-relative offsets.
VrPose WorldPoseOf(const Entity& e) {
	if (&e == &g.head) {
		return MakePose(e);
	}
	return ComposePose(g.head, e);
}

void Forward(const VrPose& pose, float out[3]) {
	out[0] = 0.0f; out[1] = 0.0f; out[2] = -1.0f;
	RotateVec(pose.orientation, out);
}

// Quaternion delta -> angular velocity in rad/s.
void AngularVelocity(const float prev[4], const float next[4], float dt_s, float out[3]) {
	// q_delta = next * conj(prev)
	const float px = -prev[0], py = -prev[1], pz = -prev[2], pw = prev[3];
	float dx = next[3] * px + next[0] * pw + next[1] * pz - next[2] * py;
	float dy = next[3] * py - next[0] * pz + next[1] * pw + next[2] * px;
	float dz = next[3] * pz + next[0] * py - next[1] * px + next[2] * pw;
	float dw = next[3] * pw - next[0] * px - next[1] * py - next[2] * pz;
	if (dw < 0.0f) { dx = -dx; dy = -dy; dz = -dz; dw = -dw; }
	const float len   = std::sqrt(dx * dx + dy * dy + dz * dz);
	if (len < 1e-6f || dt_s <= 0.0f) {
		out[0] = out[1] = out[2] = 0.0f;
		return;
	}
	const float angle = 2.0f * std::atan2(len, dw);
	const float scale = angle / (len * dt_s);
	out[0] = dx * scale;
	out[1] = dy * scale;
	out[2] = dz * scale;
}

void StepRamp(Ramp& ramp, uint64_t now_ms) {
	if (!ramp.started) {
		ramp.started = true;
		ramp.last_ms = now_ms;
	}
	const uint64_t dt = now_ms - ramp.last_ms;
	ramp.last_ms = now_ms;
	if (ramp.value == ramp.target || dt == 0) {
		return;
	}
	const bool  up    = ramp.target > ramp.value;
	const float limit = static_cast<float>(dt) /
	                    static_cast<float>(up ? RAMP_UP_MS : RAMP_DOWN_MS);
	const float dist  = up ? ramp.target - ramp.value : ramp.value - ramp.target;
	const float moved = std::min(limit, dist);
	ramp.value += up ? moved : -moved;
}

// ---- bindings ---------------------------------------------------------------

enum class BindTarget : uint8_t {
	None,
	HeadFunctionButton,
	HeadsetToggle,
	LeftTrigger, LeftGrip, LeftPrimary, LeftSecondary, LeftStickClick, LeftMenu,
	LeftTouchpad, LeftStick,
	RightTrigger, RightGrip, RightPrimary, RightSecondary, RightStickClick, RightMenu,
	RightTouchpad, RightStick,
	ModeNext, ModePrev, ModeRecenter,
	ModeCamera, ModeLeftHand, ModeRightHand, ModeLifted,
	StickModeToggle,
	EyeBlink, // Prepared for future implementation; no-op for now.
};

// Built-in defaults, used for every control the user did not rebind. Bindings are
// additive: a "Vr*" entry adds a source, it does not remove the default.
const std::pair<std::string_view, BindTarget> DEFAULT_BINDINGS[] = {
    {"VrHead:FunctionButton", BindTarget::HeadFunctionButton},
    {"VrHead:ToggleWorn", BindTarget::HeadsetToggle},
    {"VrLeft:Trigger", BindTarget::LeftTrigger},
    {"VrLeft:Grip", BindTarget::LeftGrip},
    {"VrLeft:Primary", BindTarget::LeftPrimary},
    {"VrLeft:Secondary", BindTarget::LeftSecondary},
    {"VrLeft:StickClick", BindTarget::LeftStickClick},
    {"VrLeft:Menu", BindTarget::LeftMenu},
    {"VrLeft:Touchpad", BindTarget::LeftTouchpad},
    {"VrLeft:Stick", BindTarget::LeftStick},
    {"VrRight:Trigger", BindTarget::RightTrigger},
    {"VrRight:Grip", BindTarget::RightGrip},
    {"VrRight:Primary", BindTarget::RightPrimary},
    {"VrRight:Secondary", BindTarget::RightSecondary},
    {"VrRight:StickClick", BindTarget::RightStickClick},
    {"VrRight:Menu", BindTarget::RightMenu},
    {"VrRight:Touchpad", BindTarget::RightTouchpad},
    {"VrRight:Stick", BindTarget::RightStick},
    {"VrMode:Next", BindTarget::ModeNext},
    {"VrMode:Prev", BindTarget::ModePrev},
    {"VrMode:Recenter", BindTarget::ModeRecenter},
    {"VrMode:Camera", BindTarget::ModeCamera},
    {"VrMode:LeftHand", BindTarget::ModeLeftHand},
    {"VrMode:RightHand", BindTarget::ModeRightHand},
    {"VrMode:Lifted", BindTarget::ModeLifted},
    {"VrMode:StickToggle", BindTarget::StickModeToggle},
    {"VrEye:Blink", BindTarget::EyeBlink},
};

struct KeyState {
	bool     down    = false;
	uint64_t down_at = 0;
	uint64_t up_at   = 0;
};

struct MouseButtonState {
	bool     down = false;
	int      index = -1;
	int      hand = -2; // -1 selected entity, 0 left, 1 right.
	int      entity = -1; // Entity that received the press: -2 head, 0/1 hands.
	uint8_t  button = 0;
	// The press was allowed to raise the entity's ui button; a release or
	// removal of another record must not clear it while this one is held.
	bool     ui = false;
	uint64_t down_at = 0;
	uint64_t up_at = 0;
};

struct Binding {
	SDL_Keycode key            = SDLK_UNKNOWN;
	uint8_t     mouse_button   = 0;  // SDL_BUTTON_*
	int         mouse_index    = -1; // SDL_GetMice index, or -1 for any mouse.
	uint32_t    pad_button     = 0;  // Controller::PAD_BUTTON_* for trigger bindings.
	int         sdl_pad_button = -1; // SDL_GamepadButton for "Pad:<source>" bindings.
	// Analog stick source: "Pad:<player>:<Left|Right>Stick" keymap values.
	// stick_player < 0 means no stick source; stick_side 0 = left, 1 = right.
	int stick_player = -1;
	int stick_side   = 0;
	// Inherited host-input bindings match either hand of a modifier pair, like
	// hostInput's NormalizeKey; explicit VR bindings keep exact matching.
	bool either_modifier = false;
};

BindTarget TargetFromName(std::string_view name);

// The opposite hand of a left/right modifier pair, or UNKNOWN for other keys.
// Mirrors hostInput's NormalizeKey equivalence classes.
SDL_Keycode OtherHandKey(SDL_Keycode key) {
	switch (key) {
		case SDLK_LSHIFT: return SDLK_RSHIFT;
		case SDLK_RSHIFT: return SDLK_LSHIFT;
		case SDLK_LCTRL: return SDLK_RCTRL;
		case SDLK_RCTRL: return SDLK_LCTRL;
		case SDLK_LALT: return SDLK_RALT;
		case SDLK_RALT: return SDLK_LALT;
		case SDLK_LGUI: return SDLK_RGUI;
		case SDLK_RGUI: return SDLK_LGUI;
		default: return SDLK_UNKNOWN;
	}
}

// A host input string ("Z", "Return", "Mouse:Left", "Pad:1:RightStick", ...)
// as a binding source.
Binding ParseHostInput(std::string_view host) {
	Binding out;
	if (host.starts_with("Pad:")) {
		// Analog stick source for the Vr*Stick bindings: "Pad:<player>:<side>Stick".
		const auto rest   = host.substr(4);
		const auto colon  = rest.find(':');
		if (colon != std::string_view::npos) {
			const auto player = std::atoi(std::string(rest.substr(0, colon)).c_str());
			const auto side   = rest.substr(colon + 1);
			if (player >= 0 && player < Config::MAX_PLAYERS &&
			    (side == "LeftStick" || side == "RightStick")) {
				out.stick_player = player;
				out.stick_side   = side == "RightStick" ? 1 : 0;
				return out;
			}
		} else {
			// Gamepad button/trigger binding: "Pad:<source>" (matching PAD_SOURCES).
			static constexpr std::pair<std::string_view, int> SDL_PAD_NAMES[] = {
			    {"South", SDL_GAMEPAD_BUTTON_SOUTH},
			    {"East", SDL_GAMEPAD_BUTTON_EAST},
			    {"West", SDL_GAMEPAD_BUTTON_WEST},
			    {"North", SDL_GAMEPAD_BUTTON_NORTH},
			    {"Back", SDL_GAMEPAD_BUTTON_BACK},
			    {"Guide", SDL_GAMEPAD_BUTTON_GUIDE},
			    {"Start", SDL_GAMEPAD_BUTTON_START},
			    {"LeftStick", SDL_GAMEPAD_BUTTON_LEFT_STICK},
			    {"RightStick", SDL_GAMEPAD_BUTTON_RIGHT_STICK},
			    {"LeftShoulder", SDL_GAMEPAD_BUTTON_LEFT_SHOULDER},
			    {"RightShoulder", SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER},
			    {"DpadUp", SDL_GAMEPAD_BUTTON_DPAD_UP},
			    {"DpadDown", SDL_GAMEPAD_BUTTON_DPAD_DOWN},
			    {"DpadLeft", SDL_GAMEPAD_BUTTON_DPAD_LEFT},
			    {"DpadRight", SDL_GAMEPAD_BUTTON_DPAD_RIGHT},
			    {"Misc1", SDL_GAMEPAD_BUTTON_MISC1},
			    {"RightPaddle1", SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1},
			    {"LeftPaddle1", SDL_GAMEPAD_BUTTON_LEFT_PADDLE1},
			    {"RightPaddle2", SDL_GAMEPAD_BUTTON_RIGHT_PADDLE2},
			    {"LeftPaddle2", SDL_GAMEPAD_BUTTON_LEFT_PADDLE2},
			    {"Touchpad", SDL_GAMEPAD_BUTTON_TOUCHPAD},
			};
			for (const auto& [name, btn]: SDL_PAD_NAMES) {
				if (rest == name) {
					out.sdl_pad_button = btn;
					return out;
				}
			}
			if (rest == "LeftTrigger") {
				out.pad_button = Controller::PAD_BUTTON_L2;
				return out;
			}
			if (rest == "RightTrigger") {
				out.pad_button = Controller::PAD_BUTTON_R2;
				return out;
			}
		}
	}
	// "Mouse:*" bindings apply to every mouse (mouse_index stays -1, a wildcard).
	if (host == "Mouse:Left") out.mouse_button = SDL_BUTTON_LEFT;
	else if (host == "Mouse:Middle") out.mouse_button = SDL_BUTTON_MIDDLE;
	else if (host == "Mouse:Right") out.mouse_button = SDL_BUTTON_RIGHT;
	else if (host == "Mouse:X1") out.mouse_button = SDL_BUTTON_X1;
	else if (host == "Mouse:X2") out.mouse_button = SDL_BUTTON_X2;
	if (out.mouse_button == 0) {
		out.key = SDL_GetKeyFromName(std::string(host).c_str());
	}
	return out;
}

// Single DualSense control -> VR target table, shared by the keymap importer
// (GamepadToVrTarget) and the physical pad path (ApplyPad) so both agree with
// the launcher's VR input mapping: Cross = left primary, Circle = right
// primary, Square = left secondary, Triangle = right secondary, Options =
// right menu.
struct DualSenseBind {
	const char* control;
	uint32_t    button; // Controller::PAD_BUTTON_* bit; 0 for non-button sources.
	BindTarget  target;
};

constexpr DualSenseBind DUALSENSE_BINDS[] = {
    {"Cross", Controller::PAD_BUTTON_CROSS, BindTarget::LeftPrimary},
    {"Circle", Controller::PAD_BUTTON_CIRCLE, BindTarget::RightPrimary},
    {"Square", Controller::PAD_BUTTON_SQUARE, BindTarget::LeftSecondary},
    {"Triangle", Controller::PAD_BUTTON_TRIANGLE, BindTarget::RightSecondary},
    {"L1", Controller::PAD_BUTTON_L1, BindTarget::LeftGrip},
    {"R1", Controller::PAD_BUTTON_R1, BindTarget::RightGrip},
    {"L2", Controller::PAD_BUTTON_L2, BindTarget::LeftTrigger},
    {"R2", Controller::PAD_BUTTON_R2, BindTarget::RightTrigger},
    {"L3", Controller::PAD_BUTTON_L3, BindTarget::LeftStickClick},
    {"R3", Controller::PAD_BUTTON_R3, BindTarget::RightStickClick},
    {"Options", Controller::PAD_BUTTON_OPTIONS, BindTarget::RightMenu},
    {"TouchPad", Controller::PAD_BUTTON_TOUCH_PAD, BindTarget::LeftTouchpad},
    {"Up", Controller::PAD_BUTTON_UP, BindTarget::HeadsetToggle},
    {"Down", Controller::PAD_BUTTON_DOWN, BindTarget::ModeCamera},
    {"Left", Controller::PAD_BUTTON_LEFT, BindTarget::ModeLeftHand},
    {"Right", Controller::PAD_BUTTON_RIGHT, BindTarget::ModeRightHand},
};

// Maps Gamepad control names to PSVR2 bind targets for DualSense mode.
BindTarget GamepadToVrTarget(std::string_view control) {
	for (const auto& bind: DUALSENSE_BINDS) {
		if (control == bind.control) {
			return bind.target;
		}
	}
	return BindTarget::None;
}

// Whether any button mapped to the target is held in the pad bitmask.
bool PadButtonIs(BindTarget target, uint32_t buttons) {
	for (const auto& bind: DUALSENSE_BINDS) {
		if (bind.target == target && bind.button != 0 && (buttons & bind.button) != 0) {
			return true;
		}
	}
	return false;
}

std::unordered_map<int, bool> g_pad_sdl_buttons;

struct BindingTable {
	std::unordered_map<uint8_t, std::vector<Binding>> map;
	bool vr_defaults = true;

	BindingTable() {
		const auto vr_input_mode = Config::GetVrInputMode();

		// Mouse sensitivity applies in both input modes.
		for (const auto& value: Config::GetKeymap()) {
			const std::string_view entry = value;
			if (entry.starts_with("VrMouseSensitivity=")) {
				const float s = std::strtof(
				    value.c_str() + std::string_view("VrMouseSensitivity=").size(), nullptr);
				if (std::isfinite(s)) {
					g.sensitivity = Clamp(s, 0.01f, 2.0f) * DEFAULT_SENSITIVITY;
				}
			}
		}

		if (vr_input_mode == Config::VrInputMode::DualSense) {
			bool keyboard_disabled = false;
			// Inherit bindings from Gamepad/Keyboard mappings.
			for (const auto& value: Config::GetKeymap()) {
				const std::string_view entry = value;
				if (entry == "Keyboard=Disabled") {
					keyboard_disabled = true;
					continue;
				}
				// Skip VR-specific entries and pad-specific entries.
				if (entry.starts_with("Vr") || entry.starts_with("Pad:")) {
					continue;
				}
				const auto split = entry.find('=');
				if (split == std::string_view::npos) {
					continue;
				}
				const auto control = entry.substr(0, split);
				const auto host_input = entry.substr(split + 1);
				const auto vr_target = GamepadToVrTarget(control);
				if (vr_target == BindTarget::None) {
					continue;
				}
				auto input = ParseHostInput(host_input);
				if (input.key == SDLK_UNKNOWN && input.mouse_button == 0 &&
				    input.pad_button == 0 && input.sdl_pad_button < 0 &&
				    input.stick_player < 0) {
					continue;
				}
				// hostInput treats left/right modifier keys as the same control;
				// inherited bindings must match the same way.
				input.either_modifier = OtherHandKey(input.key) != SDLK_UNKNOWN;
				Add(vr_target, input);
			}
			// When using default keyboard bindings (Keyboard=Disabled is absent),
			// inherit hostInput's DefaultKeyboardInput keys as well.
			if (!keyboard_disabled) {
				static constexpr std::pair<SDL_Keycode, BindTarget> DEFAULT_PAD_KEYS[] = {
				    {SDLK_J, BindTarget::LeftPrimary},
				    {SDLK_L, BindTarget::RightPrimary},
				    {SDLK_K, BindTarget::LeftSecondary},
				    {SDLK_I, BindTarget::RightSecondary},
				    {SDLK_Q, BindTarget::LeftGrip},
				    {SDLK_E, BindTarget::RightGrip},
				    {SDLK_Z, BindTarget::LeftTrigger},
				    {SDLK_C, BindTarget::RightTrigger},
				    {SDLK_LSHIFT, BindTarget::LeftStickClick},
				    {SDLK_LCTRL, BindTarget::RightStickClick},
				    {SDLK_RETURN, BindTarget::RightMenu},
				    {SDLK_BACKSPACE, BindTarget::LeftTouchpad},
				    {SDLK_UP, BindTarget::HeadsetToggle},
				    {SDLK_DOWN, BindTarget::ModeCamera},
				    {SDLK_LEFT, BindTarget::ModeLeftHand},
				    {SDLK_RIGHT, BindTarget::ModeRightHand},
				};
				for (const auto& [key, target]: DEFAULT_PAD_KEYS) {
					Binding input;
					input.key             = key;
					input.either_modifier = OtherHandKey(key) != SDLK_UNKNOWN;
					Add(target, input);
				}
			}
			// Eye blink and StickModeToggle have no DualSense game-button source:
			// default StickModeToggle to Create (Misc1) / Share (Back), and let
			// explicit VrEye:Blink / VrMode:StickToggle bindings override them.
			{
				Binding misc1;
				misc1.sdl_pad_button = SDL_GAMEPAD_BUTTON_MISC1;
				Add(BindTarget::StickModeToggle, misc1);
				Binding back;
				back.sdl_pad_button = SDL_GAMEPAD_BUTTON_BACK;
				Add(BindTarget::StickModeToggle, back);
			}
			bool cleared_stick_toggle = false;
			for (const auto& value: Config::GetKeymap()) {
				const std::string_view entry = value;
				if (entry.starts_with("VrEye:Blink=")) {
					const auto input = ParseHostInput(entry.substr(12));
					if (input.key == SDLK_UNKNOWN && input.mouse_button == 0 &&
					    input.pad_button == 0 && input.sdl_pad_button < 0 &&
					    input.stick_player < 0) {
						continue;
					}
					map[static_cast<uint8_t>(BindTarget::EyeBlink)].clear();
					Add(BindTarget::EyeBlink, input);
				} else if (entry.starts_with("VrMode:StickToggle=")) {
					const auto rhs = entry.substr(19);
					if (rhs == "None") {
						map[static_cast<uint8_t>(BindTarget::StickModeToggle)].clear();
						continue;
					}
					const auto input = ParseHostInput(rhs);
					if (input.key == SDLK_UNKNOWN && input.mouse_button == 0 &&
					    input.pad_button == 0 && input.sdl_pad_button < 0 &&
					    input.stick_player < 0) {
						continue;
					}
					if (!cleared_stick_toggle) {
						map[static_cast<uint8_t>(BindTarget::StickModeToggle)].clear();
						cleared_stick_toggle = true;
					}
					Add(BindTarget::StickModeToggle, input);
				}
			}
			return;
		}

		// Custom mode: use VR-specific bindings.
		// "VrUseDefaults=0" drops the built-in bindings so a fully custom map can
		// leave controls unbound.
		bool use_defaults = true;
		for (const auto& value: Config::GetKeymap()) {
			if (value == "VrUseDefaults=0") {
				use_defaults = false;
				break;
			}
		}
		vr_defaults = use_defaults;
		static constexpr SDL_Keycode DEFAULT_KEYS[] = {
		    SDLK_F13, SDLK_UNKNOWN, // HeadFunctionButton, HeadsetToggle
		    SDLK_Z, SDLK_X, SDLK_I, SDLK_K, SDLK_LSHIFT, // left
		    SDLK_UNKNOWN, SDLK_UNKNOWN, SDLK_UNKNOWN, // left menu, left touchpad, left stick
		    SDLK_C, SDLK_V, SDLK_J, SDLK_L, SDLK_LCTRL, SDLK_RETURN, // right
		    SDLK_UNKNOWN, SDLK_UNKNOWN, // right touchpad, right stick
		    SDLK_RIGHT, SDLK_LEFT, SDLK_UP, // mode cycle
		    SDLK_F9, SDLK_F10, SDLK_F12, SDLK_F14, // mode set: camera, left, right, lifted
		    SDLK_UNKNOWN, // StickModeToggle (pad Create/Share added below)
		    SDLK_UNKNOWN, // EyeBlink (no default)
		};
		static_assert(std::size(DEFAULT_KEYS) == std::size(DEFAULT_BINDINGS));
		if (use_defaults) {
			for (std::size_t i = 0; i < std::size(DEFAULT_BINDINGS); i++) {
				Add(DEFAULT_BINDINGS[i].second, Binding {DEFAULT_KEYS[i], 0});
			}
			Binding misc1;
			misc1.sdl_pad_button = SDL_GAMEPAD_BUTTON_MISC1;
			Add(BindTarget::StickModeToggle, misc1);
			Binding back;
			back.sdl_pad_button = SDL_GAMEPAD_BUTTON_BACK;
			Add(BindTarget::StickModeToggle, back);
		}
		for (const auto& value: Config::GetKeymap()) {
			const std::string_view entry = value;
			if (entry.starts_with("VrMouseSensitivity=") || !entry.starts_with("Vr")) {
				continue;
			}
			const auto split = entry.find('=');
			if (split == std::string_view::npos) {
				continue;
			}
			const auto target = TargetFromName(entry.substr(0, split));
			if (target == BindTarget::None) {
				continue;
			}
			const auto input = ParseHostInput(entry.substr(split + 1));
			if (input.key == SDLK_UNKNOWN && input.mouse_button == 0 &&
			    input.pad_button == 0 && input.sdl_pad_button < 0 &&
			    input.stick_player < 0) {
				LOGF("VR: ignoring invalid input mapping: %s\n", value.c_str());
				continue;
			}
			Add(target, input);
		}
	}

	bool CustomVrDefaults() const { return vr_defaults; }

	void Add(BindTarget target, const Binding& binding) {
		if (binding.key == SDLK_UNKNOWN && binding.mouse_button == 0 &&
		    binding.pad_button == 0 && binding.sdl_pad_button < 0 &&
		    binding.stick_player < 0) {
			return;
		}
		map[static_cast<uint8_t>(target)].push_back(binding);
	}

	// First analog stick source bound to the target, or nullptr.
	const Binding* StickSource(BindTarget target) const {
		const auto it = map.find(static_cast<uint8_t>(target));
		if (it == map.end()) {
			return nullptr;
		}
		for (const auto& b: it->second) {
			if (b.stick_player >= 0) {
				return &b;
			}
		}
		return nullptr;
	}

	// Whether the given host key or mouse button is bound to the target.
	bool Matches(BindTarget target, SDL_Keycode key, uint8_t mouse_button,
	             int mouse_index = -1) const {
		const auto it = map.find(static_cast<uint8_t>(target));
		if (it == map.end()) {
			return false;
		}
		for (const auto& b: it->second) {
			if ((key != SDLK_UNKNOWN && b.key == key) ||
			    (mouse_button != 0 && b.mouse_button == mouse_button &&
			     (b.mouse_index < 0 || b.mouse_index == mouse_index))) {
				return true;
			}
		}
		return false;
	}

	bool MouseBindingAllowed(BindTarget target, uint8_t mouse_button, int mouse_index) const {
		return vr_defaults || Matches(target, SDLK_UNKNOWN, mouse_button, mouse_index);
	}

	struct AggregateInput {
		bool     held = false;
		uint64_t down_at = 0;
		uint64_t up_at = 0;
	};

	// Hand a bind target belongs to: 0 left, 1 right, -1 not hand-specific.
	static int BindHand(BindTarget target) {
		switch (target) {
			case BindTarget::LeftTrigger:
			case BindTarget::LeftGrip:
			case BindTarget::LeftPrimary:
			case BindTarget::LeftSecondary:
			case BindTarget::LeftStickClick:
			case BindTarget::LeftMenu:
			case BindTarget::LeftTouchpad:
			case BindTarget::LeftStick:
				return 0;
			case BindTarget::RightTrigger:
			case BindTarget::RightGrip:
			case BindTarget::RightPrimary:
			case BindTarget::RightSecondary:
			case BindTarget::RightStickClick:
			case BindTarget::RightMenu:
			case BindTarget::RightTouchpad:
			case BindTarget::RightStick:
				return 1;
			default:
				return -1;
		}
	}

	AggregateInput Aggregate(BindTarget target,
	                         const std::unordered_map<SDL_Keycode, KeyState>& keys,
	                         const std::unordered_map<uint64_t, MouseButtonState>& mouse,
	                         const Controller::PadData pads[Config::MAX_PLAYERS]) const {
		AggregateInput out;
		const auto it = map.find(static_cast<uint8_t>(target));
		if (it == map.end()) {
			return out;
		}
		const int want_hand = BindHand(target);
		for (const auto& b: it->second) {
			if (b.key != SDLK_UNKNOWN) {
				// Inherited bindings also match the other hand of a modifier
				// pair, matching hostInput's left/right normalization.
				const SDL_Keycode alt =
				    b.either_modifier ? OtherHandKey(b.key) : SDLK_UNKNOWN;
				for (const SDL_Keycode code: {b.key, alt}) {
					if (code == SDLK_UNKNOWN) {
						continue;
					}
					const auto k = keys.find(code);
					if (k != keys.end() && k->second.down) {
						out.held = true;
						const uint64_t at =
						    k->second.down_at != 0 ? k->second.down_at : SDL_GetTicks();
						if (out.down_at == 0) out.down_at = at;
					} else if (k != keys.end() && k->second.up_at != 0) {
						// The aggregate releases when the last held source does,
						// so keep the latest release time.
						out.up_at =
						    out.up_at == 0 ? k->second.up_at
						                   : std::max(out.up_at, k->second.up_at);
					}
				}
			} else if (b.mouse_button != 0) {
				for (const auto& [id, state]: mouse) {
					// In two-mice mode a hand binding only sees its own mouse;
					// hand -1 means the selected entity and matches either side.
					if (want_hand >= 0 && state.hand >= 0 && state.hand != want_hand) {
						continue;
					}
					if ((b.mouse_index < 0 || state.index == b.mouse_index) &&
					    (id & 0xff) == b.mouse_button) {
						if (state.down) {
							out.held = true;
							if (out.down_at == 0) out.down_at = state.down_at;
						} else if (state.up_at != 0) {
							out.up_at = out.up_at == 0 ? state.up_at
							                           : std::max(out.up_at, state.up_at);
						}
					}
				}
			} else if (b.sdl_pad_button >= 0) {
				const auto p = g_pad_sdl_buttons.find(b.sdl_pad_button);
				if (p != g_pad_sdl_buttons.end() && p->second) {
					out.held = true;
					if (out.down_at == 0) out.down_at = SDL_GetTicks();
				}
			} else if (b.pad_button != 0) {
				if (pads[0].connected && (pads[0].buttons & b.pad_button) != 0) {
					out.held = true;
					if (out.down_at == 0) out.down_at = SDL_GetTicks();
				}
			} else if (b.stick_player >= 0) {
				const auto& pad = pads[b.stick_player];
				const float x = b.stick_side != 0 ? pad.right_stick_x : pad.left_stick_x;
				const float y = b.stick_side != 0 ? pad.right_stick_y : pad.left_stick_y;
				if (std::abs(x - 128) > 8 || std::abs(y - 128) > 8) {
					out.held = true;
					if (out.down_at == 0) out.down_at = SDL_GetTicks();
				}
			}
		}
		return out;
	}

	// Down state of a target given held keys and (mouse_index * 256 + button).
	bool Down(BindTarget target,
	          const std::unordered_map<SDL_Keycode, KeyState>& keys,
	          const std::unordered_map<uint64_t, MouseButtonState>& mouse,
	          const Controller::PadData pads[Config::MAX_PLAYERS]) const {
		return Aggregate(target, keys, mouse, pads).held;
	}
};

BindTarget TargetFromName(std::string_view name) {
	for (const auto& [n, t]: DEFAULT_BINDINGS) {
		if (n == name) {
			return t;
		}
	}
	return BindTarget::None;
}

// Built lazily on first use: the constructor reads Config::GetKeymap(), which is
// only valid after Config::Initialize() — long after static initialization.
std::optional<BindingTable> g_bindings;
bool                        g_bindings_ready = false;

const BindingTable& Bindings() {
	if (!g_bindings_ready) {
		g_bindings.emplace();
		g_bindings_ready = true;
	}
	return *g_bindings;
}

// Held host input, fed by the window layer.
std::unordered_map<SDL_Keycode, KeyState>      g_keys;
std::unordered_map<uint64_t, MouseButtonState> g_mouse_buttons;

// "Close eyes" button: the Eye:Blink binding must be held for EYE_BLINK_MS to
// close the eyes and stay released for the same time to reopen them, so a
// quick tap does nothing and a held press reads as a deliberate blink.
constexpr uint64_t EYE_BLINK_MS   = 50;
uint64_t          g_blink_binding_down_at = 0;
uint64_t          g_blink_binding_up_at   = 0;
bool              g_blink_binding_held    = false;
bool              g_eyes_closed   = false;

bool EyeClosed(uint64_t now_ms) {
	const auto input = Bindings().Aggregate(BindTarget::EyeBlink, g_keys, g_mouse_buttons, g.pads);
	if (input.held != g_blink_binding_held) {
		if (input.held) {
			g_blink_binding_down_at = input.down_at != 0 ? input.down_at : now_ms;
			g_blink_binding_up_at   = 0;
		} else {
			g_blink_binding_up_at   = input.up_at != 0 ? input.up_at : now_ms;
			g_blink_binding_down_at = 0;
		}
		g_blink_binding_held = input.held;
	}
	const uint64_t down_at = g_blink_binding_down_at != 0 ? g_blink_binding_down_at : now_ms;
	const uint64_t up_at   = g_blink_binding_up_at != 0 ? g_blink_binding_up_at : now_ms;
	if (input.held) {
		if (!g_eyes_closed && now_ms - down_at >= EYE_BLINK_MS) g_eyes_closed = true;
	} else if (g_eyes_closed && now_ms - up_at >= EYE_BLINK_MS) {
		g_eyes_closed = false;
		g_blink_binding_up_at = 0;
	}
	return g_eyes_closed;
}

Entity& SelectedEntity(Mode mode) {
	switch (mode) {
		case Mode::LeftHand: return g.hands[0];
		case Mode::RightHand: return g.hands[1];
		default: return g.head;
	}
}

void CycleMode(int delta) {
	const int count = 4;
	const int next  = (static_cast<int>(g.mode) + delta + count) % count;
	g.mode          = static_cast<Mode>(next);
	LOGF("VR mode: %s\n", ModeName(g.mode));
}

void Recenter();

void SetMode(Mode mode) {
	if (g.mode != mode) {
		g.mode = mode;
		LOGF("VR mode: %s\n", ModeName(mode));
	}
}

// Polls the mode-switch bindings (keys and mouse buttons) for rising edges. Holding
// the camera-mode key for two seconds recenters the playspace instead.
void UpdateModeSwitches(uint64_t now_ms) {
	static constexpr BindTarget TARGETS[VirtualState::MODE_BINDS] = {
	    BindTarget::ModeNext,   BindTarget::ModePrev,   BindTarget::ModeRecenter,
	    BindTarget::ModeCamera, BindTarget::ModeLeftHand, BindTarget::ModeRightHand,
	    BindTarget::ModeLifted,
	};
	const auto& bindings = Bindings();
	const bool  dualsense_pad =
	    Config::GetVrInputMode() == Config::VrInputMode::DualSense && g.pads[0].connected;
	for (int i = 0; i < VirtualState::MODE_BINDS; i++) {
		const bool down =
		    bindings.Down(TARGETS[i], g_keys, g_mouse_buttons, g.pads) ||
		    (dualsense_pad && PadButtonIs(TARGETS[i], g.pads[0].buttons));
		if (down && !g.mode_was[i]) {
			switch (TARGETS[i]) {
				case BindTarget::ModeNext: CycleMode(+1); break;
				case BindTarget::ModePrev: CycleMode(-1); break;
				case BindTarget::ModeRecenter: Recenter(); break;
				case BindTarget::ModeCamera: SetMode(Mode::Camera); break;
				case BindTarget::ModeLeftHand: SetMode(Mode::LeftHand); break;
				case BindTarget::ModeRightHand: SetMode(Mode::RightHand); break;
				case BindTarget::ModeLifted: SetMode(Mode::Lifted); break;
				default: break;
			}
		}
		g.mode_was[i] = down;
	}
	const bool headset_toggle =
	    bindings.Down(BindTarget::HeadsetToggle, g_keys, g_mouse_buttons, g.pads) ||
	    (dualsense_pad && PadButtonIs(BindTarget::HeadsetToggle, g.pads[0].buttons));
	if (headset_toggle && !g.headset_toggle_was) {
		g.headset_worn = !g.headset_worn;
		LOGF("VR: headset %s\n", g.headset_worn ? "worn" : "removed");
	}
	g.headset_toggle_was = headset_toggle;
	const bool stick_toggle =
	    bindings.Down(BindTarget::StickModeToggle, g_keys, g_mouse_buttons, g.pads);
	if (stick_toggle && !g.stick_toggle_was) {
		g.stick_to_vr = !g.stick_to_vr;
		LOGF("VR right stick mode: %s\n", g.stick_to_vr ? "PSVR2 stick" : "camera/hands");
	}
	g.stick_toggle_was = stick_toggle;
	const bool camera_held = g.mode_was[3];
	if (camera_held) {
		if (g.camera_down_ms == 0) {
			g.camera_down_ms    = now_ms;
			g.camera_recentered = false;
		} else if (!g.camera_recentered && now_ms - g.camera_down_ms >= 2000) {
			Recenter();
			g.camera_recentered = true;
		}
	} else {
		g.camera_down_ms    = 0;
		g.camera_recentered = false;
	}
}

void UpdateLookFromPad(uint64_t now_ms) {
	if (g.look_stamp_ms == 0) {
		g.look_stamp_ms = now_ms;
		return;
	}
	const uint64_t dt_ms = now_ms - g.look_stamp_ms;
	if (dt_ms == 0) {
		return;
	}
	g.look_stamp_ms = now_ms;
	const float dt  = std::min(static_cast<float>(dt_ms) * 0.001f, 0.1f);
	if (g.mode == Mode::Lifted) {
		return;
	}
	Entity& target = SelectedEntity(g.mode);

	// Left stick translates the active entity (strafe + forward/back) and
	// right stick rotates it (yaw + pitch) when stick_to_vr is off.
	if (!g.stick_to_vr) {
		constexpr float STICK_MOVE_SPEED = 1.2f; // m/s at full deflection.
		constexpr float STICK_LOOK_SPEED = 2.2f; // rad/s at full deflection.
		constexpr float STICK_DEADZONE   = 0.12f;

		const float lx =
		    Clamp((static_cast<float>(g.pads[0].left_stick_x) - 128.0f) / 127.0f, -1.0f, 1.0f);
		const float ly =
		    Clamp((static_cast<float>(g.pads[0].left_stick_y) - 128.0f) / 127.0f, -1.0f, 1.0f);
		const float move_x = std::abs(lx) > STICK_DEADZONE ? lx : 0.0f;
		const float move_z = std::abs(ly) > STICK_DEADZONE ? -ly : 0.0f;
		if (move_x != 0.0f || move_z != 0.0f) {
			const VrPose pose   = WorldPoseOf(target);
			float        fwd[3] = {0.0f, 0.0f, -1.0f};
			float        rgt[3] = {1.0f, 0.0f, 0.0f};
			RotateVec(pose.orientation, fwd);
			RotateVec(pose.orientation, rgt);
			float delta[3];
			for (int i = 0; i < 3; i++) {
				delta[i] = (rgt[i] * move_x + fwd[i] * move_z) * STICK_MOVE_SPEED * dt;
			}
			if (&target == &g.head) {
				target.x += delta[0];
				target.y += delta[1];
				target.z += delta[2];
			} else {
				float qh[4];
				EulerToQuat(g.head.yaw, g.head.pitch, g.head.roll, qh);
				RotateVecInverse(qh, delta);
				target.x += delta[0];
				target.y += delta[1];
				target.z += delta[2];
			}
		}

		const float rx =
		    Clamp((static_cast<float>(g.pads[0].right_stick_x) - 128.0f) / 127.0f, -1.0f, 1.0f);
		const float ry =
		    Clamp((static_cast<float>(g.pads[0].right_stick_y) - 128.0f) / 127.0f, -1.0f, 1.0f);
		if (std::abs(rx) > STICK_DEADZONE) {
			target.yaw -= rx * STICK_LOOK_SPEED * dt;
		}
		if (std::abs(ry) > STICK_DEADZONE) {
			target.pitch = Clamp(target.pitch - ry * STICK_LOOK_SPEED * dt, -1.55f, 1.55f);
		}
	}

	// Controller gyroscope rotates the active entity (head or selected hand).
	if (g.pads[0].connected) {
		constexpr float GYRO_DEADZONE = 0.03f; // rad/s
		const float     gx            = g.pads[0].angular_velocity_x;
		const float     gy            = g.pads[0].angular_velocity_y;
		const float     gz            = g.pads[0].angular_velocity_z;
		if (std::abs(gx) > GYRO_DEADZONE) {
			target.pitch = Clamp(target.pitch + gx * dt, -1.55f, 1.55f);
		}
		if (std::abs(gy) > GYRO_DEADZONE) {
			target.yaw += gy * dt;
		}
		if (std::abs(gz) > GYRO_DEADZONE && &target != &g.head) {
			target.roll += gz * dt;
		}
	}
}

void Recenter() {
	const int resistance[2] = {g.hands[0].trigger_resistance, g.hands[1].trigger_resistance};
	// Held mouse buttons live in the ui fields; keep them so a button held
	// across a recenter still releases cleanly instead of sticking.
	const auto head_ui  = g.head.ui;
	const auto hand0_ui = g.hands[0].ui;
	const auto hand1_ui = g.hands[1].ui;
	g.ready    = true;
	g.head     = Entity {};
	g.head.ui  = head_ui;
	g.head.y   = EYE_HEIGHT;
	g.hands[0] = Entity {};
	g.hands[0].ui = hand0_ui;
	g.hands[1] = Entity {};
	g.hands[1].ui = hand1_ui;
	// Rest the controllers at the sides, slightly forward. Hand entities hold
	// head-relative offsets: x/z are head-local (so -z is forward) and y is the
	// height offset from the head.
	g.hands[0].x    = -0.25f; g.hands[0].y = -0.4f; g.hands[0].z = -0.35f;
	g.hands[0].roll = 0.35f;
	g.hands[1].x    = 0.25f;  g.hands[1].y = -0.4f; g.hands[1].z = -0.35f;
	g.hands[1].roll = -0.35f;
	g.hands[0].trigger_resistance = resistance[0];
	g.hands[1].trigger_resistance = resistance[1];
	// Input state (mode_was, camera timing, pad snapshots) is deliberately left
	// alone: it belongs to the key/poll side, not to the pose reset.
	LOGF("VR: recentered\n");
}

#ifdef _WIN32
// The Raw Input device path identifies the physical mouse independently of
// enumeration order; empty when the device has no Raw Input entry.
std::string PersistentMousePath(SDL_MouseID which) {
	UINT count = 0;
	if (GetRawInputDeviceList(nullptr, &count, sizeof(RAWINPUTDEVICELIST)) ==
	        static_cast<UINT>(-1) ||
	    count == 0) {
		return {};
	}
	std::vector<RAWINPUTDEVICELIST> devices(count);
	if (GetRawInputDeviceList(devices.data(), &count, sizeof(RAWINPUTDEVICELIST)) ==
	    static_cast<UINT>(-1)) {
		return {};
	}
	for (const auto& device : devices) {
		// SDL_MouseID is the truncated Raw Input handle, like SDL itself uses.
		if (device.dwType != RIM_TYPEMOUSE ||
		    static_cast<SDL_MouseID>(reinterpret_cast<uintptr_t>(device.hDevice)) != which) {
			continue;
		}
		wchar_t path[1024];
		// pcbSize counts characters for RIDI_DEVICENAME, not bytes.
		UINT    size = static_cast<UINT>(sizeof(path) / sizeof(path[0]));
		if (GetRawInputDeviceInfoW(device.hDevice, RIDI_DEVICENAME, path, &size) ==
		    static_cast<UINT>(-1)) {
			return {};
		}
		const int needed = WideCharToMultiByte(CP_UTF8, 0, path, -1, nullptr, 0, nullptr,
		                                       nullptr);
		if (needed <= 1) {
			return {};
		}
		std::string utf8(static_cast<size_t>(needed - 1), '\0');
		WideCharToMultiByte(CP_UTF8, 0, path, -1, utf8.data(), needed, nullptr, nullptr);
		return utf8;
	}
	return {};
}
#endif

// "<index>#<name>", the identifier saved before persistent device paths
// existed; still matched so old configurations keep working.
std::string LegacyMouseId(SDL_MouseID which) {
	int              count = 0;
	const SDL_MouseID* mice = SDL_GetMice(&count);
	std::string      result;
	for (int i = 0; i < count; i++) {
		if (mice[i] == which) {
			const char* name = SDL_GetMouseNameForID(which);
			result = std::to_string(i) + "#" + (name != nullptr ? name : "mouse");
			break;
		}
	}
	SDL_free(const_cast<SDL_MouseID*>(mice));
	return result;
}

// Stable across processes: the Raw Input device path on Windows, the
// "<index>#<name>" form elsewhere or when the lookup fails. The launcher
// saves the same string.
std::string StableMouseId(SDL_MouseID which) {
#ifdef _WIN32
	if (const auto path = PersistentMousePath(which); !path.empty()) {
		return path;
	}
#endif
	return LegacyMouseId(which);
}

// The stable and legacy identifiers of a mouse, cached per SDL_MouseID. The
// Raw Input and name lookups are too costly for every motion event, so the
// cache is keyed on the SDL_GetMice enumeration: any device add or remove
// changes the list and invalidates every entry.
std::pair<std::string, std::string> MouseIds(SDL_MouseID which) {
	int              count = 0;
	const SDL_MouseID* mice = SDL_GetMice(&count);
	const std::vector<SDL_MouseID> current(mice, mice + count);
	SDL_free(const_cast<SDL_MouseID*>(mice));
	static std::vector<SDL_MouseID>              g_mouse_enum;
	static std::unordered_map<uint32_t, std::pair<std::string, std::string>>
	    g_mouse_ids;
	if (current != g_mouse_enum) {
		g_mouse_enum = current;
		g_mouse_ids.clear();
	}
	const auto key = static_cast<uint32_t>(which);
	auto [it, inserted] = g_mouse_ids.try_emplace(key);
	if (inserted) {
		it->second = {StableMouseId(which), LegacyMouseId(which)};
	}
	return it->second;
}

// Which hand a physical mouse drives: 0 left, 1 right, -1 selected entity,
// -2 ignored. The configured ids are stable strings; both the current and
// the legacy "<index>#<name>" forms are matched so saved configurations
// keep working. Empty leaves that hand unassigned.
int MouseHand(SDL_MouseID which) {
	if (!Config::VrTwoMiceEnabled()) {
		return -1;
	}
	const auto&  left  = Config::GetVrMouseLeft();
	const auto&  right = Config::GetVrMouseRight();
	const auto   [id, old] = MouseIds(which);
	const auto   saved = [&](const std::string& configured) {
		return !configured.empty() && (configured == id || configured == old);
	};
	if (saved(left)) {
		return 0;
	}
	if (right != left && saved(right)) {
		return 1;
	}
	return -2;
}

// ---- gamepad -> hands -------------------------------------------------------

void RefreshPad(uint64_t now_ms) {
	if (now_ms - g.pad_stamp_ms < 8) {
		return;
	}
	g.pad_stamp_ms = now_ms;
	for (int i = 0; i < Config::MAX_PLAYERS; i++) {
		g.pad_valid[i] = Controller::GetPlayerStateSnapshot(i, &g.pads[i]);
		if (!g.pad_valid[i]) {
			g.pads[i] = {};
		}
	}
}

// The player-0 pad snapshot onto a hand: the left half of the pad drives the left
// controller and the right half the right one.
void ApplyPad(Entity& hand, const Controller::PadData& pad, int hand_index) {
	const bool left = hand_index == 0;
	const auto stick = [](int v) {
		return Clamp(static_cast<float>(v - 128) / 127.0f, -1.0f, 1.0f);
	};
	const auto axis01 = [](int v) { return Clamp(static_cast<float>(v) / 255.0f, 0.0f, 1.0f); };
	hand.pad_stick_x  = stick(left ? pad.left_stick_x : pad.right_stick_x);
	// Same conversion as the explicit stick binding: neutral 128 must map to 0
	// before the Y inversion, not be centred a second time by stick().
	const int pad_stick_y = left ? pad.left_stick_y : pad.right_stick_y;
	hand.pad_stick_y  =
	    Clamp((128.0f - static_cast<float>(pad_stick_y)) / 127.0f, -1.0f, 1.0f);
	hand.pad_trigger  = axis01(left ? pad.analog_buttons_l2 : pad.analog_buttons_r2);
	hand.imu_external = pad.connected;
	if (pad.connected) {
		const auto pad_down = [&](BindTarget t) { return PadButtonIs(t, pad.buttons); };
		hand.pad_primary   = pad_down(left ? BindTarget::LeftPrimary
		                                  : BindTarget::RightPrimary);
		hand.pad_secondary = pad_down(left ? BindTarget::LeftSecondary
		                                  : BindTarget::RightSecondary);
		// Options is the right-hand menu, like the launcher's VrRight:Menu.
		hand.pad_menu = !left && pad_down(BindTarget::RightMenu);
		hand.pad_stick_click =
		    pad_down(left ? BindTarget::LeftStickClick : BindTarget::RightStickClick);
		hand.pad_touchpad = left && pad_down(BindTarget::LeftTouchpad);
		hand.pad_grip = pad_down(left ? BindTarget::LeftGrip : BindTarget::RightGrip);
		std::memcpy(hand.pad_accel, &pad.acceleration_x, sizeof(hand.pad_accel));
		std::memcpy(hand.pad_gyro, &pad.angular_velocity_x, sizeof(hand.pad_gyro));
		std::memcpy(hand.pad_orientation, &pad.orientation_x, sizeof(hand.pad_orientation));
	} else {
		hand.pad_primary = hand.pad_secondary = hand.pad_menu = hand.pad_stick_click =
		    hand.pad_touchpad = hand.pad_grip = false;
		hand.pad_stick_x = hand.pad_stick_y = hand.pad_trigger = 0.0f;
	}
}

// Simulated finger curl: the grip closes every finger and the trigger extends the
// index.
void ApplyFingers(Entity& hand, float trigger, float grip) {
	hand.fingers[0] = grip * 0.5f;                            // thumb
	hand.fingers[1] = Clamp(grip - trigger * 0.9f, 0.0f, 1.0f); // index follows the trigger
	hand.fingers[2] = Clamp(grip + 0.25f, 0.0f, 1.0f);
	hand.fingers[3] = Clamp(grip + 0.25f, 0.0f, 1.0f);
	hand.fingers[4] = grip;                                   // pinky
}

// Integrate IMU for entities driven by the mouse.
void UpdateImu(Entity& e, const VrPose& pose, uint64_t now_ms) {
	if (e.last_ms == 0) {
		e.last_pose = pose;
		std::memcpy(e.imu_quat, pose.orientation, sizeof(e.imu_quat));
		e.last_ms = now_ms;
		return;
	}
	const float dt = static_cast<float>(now_ms - e.last_ms) * 0.001f;
	if (dt == 0.0f) {
		// Same tick: leave the history alone so the next read does not see a
		// velocity or acceleration pulse from a replaced baseline.
		return;
	}
	if (dt > 0.5f) {
		// After a gap, reset the published motion state together so the first
		// read does not return pre-gap velocity, gyro or acceleration.
		e.last_pose = pose;
		std::memcpy(e.imu_quat, pose.orientation, sizeof(e.imu_quat));
		std::memset(e.vel, 0, sizeof(e.vel));
		std::memset(e.gyro, 0, sizeof(e.gyro));
		e.accel[0] = 0.0f;
		e.accel[1] = 9.81f;
		e.accel[2] = 0.0f;
		e.last_ms  = now_ms;
		return;
	}
	// Linear acceleration: differentiate the previous frame velocity, then add
	// gravity so a resting controller reads about +9.81 m/s^2 on y.
	constexpr float k = 0.35f;
	for (int i = 0; i < 3; i++) {
		const float v = (pose.position[i] - e.last_pose.position[i]) / dt;
		const float a = (v - e.vel[i]) / dt;
		e.vel[i] = v;
		e.accel[i] = e.accel[i] * (1.0f - k) + (a + (i == 1 ? 9.81f : 0.0f)) * k;
	}
	AngularVelocity(e.imu_quat, pose.orientation, dt, e.gyro);
	std::memcpy(e.imu_quat, pose.orientation, sizeof(e.imu_quat));
	e.last_pose = pose;
	e.last_ms   = now_ms;
}

// ---- backend ----------------------------------------------------------------

class VirtualBackend final : public VrBackend {
public:
	VirtualBackend() = default;

	bool IsActive() const override { return Config::VrEnabled(); }

	VrHeadState GetHead() override {
		std::lock_guard lock(g.mutex);
		// The clock is sampled under the lock so its timestamp describes the
		// input state this query actually reads.
		const uint64_t now = SDL_GetTicks();
		if (!g.ready) {
			Recenter();
		}
		Bindings();
		RefreshPad(now);
		UpdateModeSwitches(now);
		UpdateLookFromPad(now);
		const bool function =
		    Bindings().Down(BindTarget::HeadFunctionButton, g_keys, g_mouse_buttons, g.pads);

		VrHeadState head {};
		head.pose            = MakePose(g.head);
		head.proximity       = g.headset_worn;
		head.function_button = function;
		head.eyes_closed     = EyeClosed(now);
		// Gaze is the head forward ray, one metre out. Without eye tracking the
		// guest falls back to the screen centre.
		if (Config::VrEyeTrackingEnabled()) {
			head.gaze      = head.pose;
			float fwd[3];
			Forward(head.pose, fwd);
			for (int i = 0; i < 3; i++) {
				head.gaze.position[i] += fwd[i];
			}
			head.gaze_valid = true;
		}
		return head;
	}

	VrPose GetOriginInStage() override {
		// No room-scale stage: the local floor sits at y = 0 under the head.
		return {};
	}

	VrSenseState GetController(int hand) override {
		std::lock_guard lock(g.mutex);
		const uint64_t now = SDL_GetTicks();
		if (!g.ready) {
			Recenter();
		}
		Bindings();
		RefreshPad(now);
		UpdateModeSwitches(now);
		UpdateLookFromPad(now);
		if (hand < 0 || hand > 1) {
			return {};
		}
		Entity& e = g.hands[hand];

		ApplyPad(e, g.pads[0], hand);
		// Analog targets combine the pad's values with the digital sources
		// (key bindings and mouse buttons); the ramps turn them into trigger pulls.
		const auto& bindings = Bindings();
		const BindTarget trig = hand == 0 ? BindTarget::LeftTrigger : BindTarget::RightTrigger;
		const BindTarget grip = hand == 0 ? BindTarget::LeftGrip : BindTarget::RightGrip;
		const BindTarget prim = hand == 0 ? BindTarget::LeftPrimary : BindTarget::RightPrimary;
		const BindTarget sec  = hand == 0 ? BindTarget::LeftSecondary : BindTarget::RightSecondary;
		const BindTarget click = hand == 0 ? BindTarget::LeftStickClick : BindTarget::RightStickClick;
		const BindTarget menu  = hand == 0 ? BindTarget::LeftMenu : BindTarget::RightMenu;
		const BindTarget touch = hand == 0 ? BindTarget::LeftTouchpad : BindTarget::RightTouchpad;
		e.trigger.target = std::max(
		    e.pad_trigger, bindings.Down(trig, g_keys, g_mouse_buttons, g.pads) ? 1.0f : 0.0f);
		e.grip.target = std::max(e.pad_grip ? 1.0f : 0.0f,
		                          (bindings.Down(grip, g_keys, g_mouse_buttons, g.pads) || e.ui.grip)
		                              ? 1.0f
		                              : 0.0f);
		const bool bind_primary   = bindings.Down(prim, g_keys, g_mouse_buttons, g.pads);
		const bool bind_secondary = bindings.Down(sec, g_keys, g_mouse_buttons, g.pads);
		const bool bind_click     = bindings.Down(click, g_keys, g_mouse_buttons, g.pads);
		const bool bind_menu      = bindings.Down(menu, g_keys, g_mouse_buttons, g.pads);
		const bool bind_touch     = bindings.Down(touch, g_keys, g_mouse_buttons, g.pads);
		StepRamp(e.trigger, now);
		StepRamp(e.grip, now);

		ApplyFingers(e, e.trigger.value, e.grip.value);

		// A "Vr*Stick=Pad:<player>:<side>Stick" binding replaces the default
		// same-side pad stick for this hand. When sticks are driving the camera
		// or selected hand (!g.stick_to_vr), suppress the default stick
		// passthrough on both hands.
		float stick_x = e.pad_stick_x;
		float stick_y = e.pad_stick_y;
		if (!g.stick_to_vr && !Config::VrTwoMiceEnabled() && g.mode != Mode::Lifted) {
			stick_x = 0.0f;
			stick_y = 0.0f;
		}
		if (const Binding* src = bindings.StickSource(
		        hand == 0 ? BindTarget::LeftStick : BindTarget::RightStick);
		    src != nullptr && src->stick_player < Config::MAX_PLAYERS &&
		    g.pad_valid[src->stick_player]) {
			const auto& pad = g.pads[src->stick_player];
			const int   sx  = src->stick_side != 0 ? pad.right_stick_x : pad.left_stick_x;
			const int   sy  = src->stick_side != 0 ? pad.right_stick_y : pad.left_stick_y;
			stick_x         = Clamp((static_cast<float>(sx) - 128.0f) / 127.0f, -1.0f, 1.0f);
			stick_y         = Clamp((128.0f - static_cast<float>(sy)) / 127.0f, -1.0f, 1.0f);
		}

		VrSenseState out {};
		out.connected          = true;
		// In Lifted mode the reported pose is an inspection pose computed on the
		// fly; the saved hand offsets stay untouched so leaving Lifted returns
		// to the position the user set.
		VrPose shown_pose = WorldPoseOf(e);
		if (g.mode == Mode::Lifted) {
			Entity shown   = e;
			shown.x        = hand == 0 ? -0.18f : 0.18f;
			shown.y        = 0.05f;
			shown.z        = -0.45f;
			shown.yaw      = shown.pitch = 0.0f;
			shown_pose     = WorldPoseOf(shown);
		}
		out.pose               = shown_pose;
		out.trigger            = e.trigger.value;
		out.grip               = e.grip.value;
		out.stick_x            = stick_x;
		out.stick_y            = stick_y;
		out.stick_click        = e.pad_stick_click || bind_click;
		out.primary            = e.pad_primary || e.ui.primary || bind_primary;
		out.secondary          = e.pad_secondary || e.ui.secondary || bind_secondary;
		out.menu               = e.pad_menu || bind_menu;
		out.touchpad_down      = e.pad_touchpad || bind_touch;
		out.touchpad_x         = 0.5f;
		out.touchpad_y         = 0.5f;
		out.trigger_resistance = e.trigger_resistance;
		std::memcpy(out.fingers, e.fingers, sizeof(out.fingers));

		if (e.imu_external) {
			std::memcpy(out.acceleration, e.pad_accel, sizeof(out.acceleration));
			std::memcpy(out.angular_velocity, e.pad_gyro, sizeof(out.angular_velocity));
			// The pad quaternion stays zero until its sensors report; fall back to
			// the pose orientation then.
			if (e.pad_orientation[3] != 0.0f) {
				std::memcpy(out.orientation, e.pad_orientation, sizeof(out.orientation));
			} else {
				std::memcpy(out.orientation, out.pose.orientation, sizeof(out.orientation));
			}
		} else {
			UpdateImu(e, out.pose, now);
			std::memcpy(out.acceleration, e.accel, sizeof(out.acceleration));
			std::memcpy(out.angular_velocity, e.gyro, sizeof(out.angular_velocity));
			std::memcpy(out.orientation, out.pose.orientation, sizeof(out.orientation));
		}
		out.timestamp = LibKernel::KernelGetProcessTime();
		return out;
	}

	void SetHaptics(int hand, float amplitude, float frequency) override {
		if (hand < 0 || hand > 1) return;
		std::lock_guard lock(g.mutex);
		g.haptic_level[hand]     = Clamp(amplitude, 0.0f, 1.0f);
		g.haptic_frequency[hand] = Clamp(frequency, 0.0f, 1.0f);
		const float level = std::max(g.haptic_level[0], g.haptic_level[1]);
		const float freq  = std::max(g.haptic_frequency[0], g.haptic_frequency[1]);
		(void)freq;
		Controller::SetPlayerVibration(0, static_cast<uint8_t>(level * 160.0f),
		                               static_cast<uint8_t>(level * 255.0f));
	}

	void SetTriggerResistance(int hand, int mode) override {
		if (hand >= 0 && hand < 2) {
			std::lock_guard lock(g.mutex);
			g.hands[hand].trigger_resistance = mode;
		}
	}
};

VirtualBackend g_backend;

// ---- input events -----------------------------------------------------------

// Position of a physical mouse in SDL_GetMice order, or -1 for touch/pen/unknown.
// Outside relative mouse mode SDL reports which == 0 ("the mouse"); that maps
// to the primary device so single-mouse controls keep working.
int MouseIndex(int which) {
	if (which == 0) {
		return 0;
	}
	if (which < 0 || static_cast<SDL_MouseID>(which) == SDL_TOUCH_MOUSEID ||
	    static_cast<SDL_MouseID>(which) == SDL_PEN_MOUSEID) {
		return -1;
	}
	int              count = 0;
	const SDL_MouseID* mice = SDL_GetMice(&count);
	int              result = -1;
	for (int i = 0; i < count; i++) {
		if (mice[i] == static_cast<SDL_MouseID>(which)) {
			result = i;
			break;
		}
	}
	SDL_free(const_cast<SDL_MouseID*>(mice));
	return result;
}

Entity& EntityForButtonState(int entity) {
	return entity == 0 ? g.hands[0] : entity == 1 ? g.hands[1] : g.head;
}

// ui.* is the OR of every mouse record still held on the entity: releasing or
// removing one source recomputes it so a button another mouse still holds
// stays active, and dropping the last contributor releases it.
void RefreshUiButtons(int entity) {
	Entity& e = EntityForButtonState(entity);
	e.ui   = {};
	for (const auto& [id, state]: g_mouse_buttons) {
		if (!state.down || state.entity != entity || !state.ui) {
			continue;
		}
		if (state.button == SDL_BUTTON_LEFT) {
			e.ui.primary = true;
		} else if (state.button == SDL_BUTTON_RIGHT) {
			e.ui.secondary = true;
		} else if (state.button == SDL_BUTTON_MIDDLE) {
			e.ui.grip = true;
		}
	}
}

void EnsureReady(Entity&) {
	if (!g.ready) {
		Recenter();
	}
}

void ApplyLook(Entity& e, float dx, float dy) {
	e.yaw   -= dx * g.sensitivity;
	e.pitch -= dy * g.sensitivity;
	e.pitch  = Clamp(e.pitch, -1.55f, 1.55f);
}

void ApplyDolly(Entity& e, float forward, float up) {
	const VrPose pose = WorldPoseOf(e);
	float        fwd[3] = {0.0f, 0.0f, -1.0f};
	float        upv[3] = {0.0f, 1.0f, 0.0f};
	RotateVec(pose.orientation, fwd);
	if (&e != &g.head) {
		upv[0] = 0.0f; upv[1] = 1.0f; upv[2] = 0.0f;
		RotateVec(pose.orientation, upv);
	}
	float delta[3];
	for (int i = 0; i < 3; i++) {
		delta[i] = fwd[i] * forward * POSITION_SPEED + upv[i] * up * HEIGHT_SPEED;
	}
	if (&e == &g.head) {
		e.x += delta[0];
		e.y += delta[1];
		e.z += delta[2];
		return;
	}
	// Hand entities store head-local offsets: rotate the world-space delta back
	// into the head's frame before applying it.
	float qh[4];
	EulerToQuat(g.head.yaw, g.head.pitch, g.head.roll, qh);
	RotateVecInverse(qh, delta);
	e.x += delta[0];
	e.y += delta[1];
	e.z += delta[2];
}

} // namespace

VrBackend& VirtualBackend() {
	return g_backend;
}

bool VirtualEyeClosed() {
	if (!Config::VrEnabled()) {
		return false;
	}
	std::lock_guard lock(g.mutex);
	Bindings();
	return EyeClosed(SDL_GetTicks());
}

void VirtualInputKey(int key_code, bool down) {
	if (!Config::VrEnabled()) {
		return;
	}
	std::lock_guard lock(g.mutex);
	Bindings();
	const SDL_Keycode key = static_cast<SDL_Keycode>(key_code);
	auto&             state = g_keys[key];
	if (down) {
		if (!state.down) {
			state.down_at = SDL_GetTicks();
		}
		state.up_at = 0;
	} else if (state.down) {
		state.up_at = SDL_GetTicks();
	}
	state.down = down;
}

void VirtualInputPadButton(int sdl_button, bool down) {
	if (!Config::VrEnabled()) {
		return;
	}
	std::lock_guard lock(g.mutex);
	Bindings();
	g_pad_sdl_buttons[sdl_button] = down;
}

void VirtualInputMouseMotion(int which, float delta_x, float delta_y) {
	if (!Config::VrEnabled() || (delta_x == 0.0f && delta_y == 0.0f)) {
		return;
	}
	std::lock_guard lock(g.mutex);
	Bindings();
	const int index = MouseIndex(which);
	if (index < 0) {
		return;
	}
	const int hand = MouseHand(static_cast<SDL_MouseID>(which));
	if (hand == -2) {
		return; // Third mouse or more: ignored.
	}
	Entity& target = hand >= 0 ? g.hands[hand] : SelectedEntity(g.mode);
	EnsureReady(target);
	ApplyLook(target, delta_x, delta_y);
}

void VirtualInputMouseButton(int which, uint8_t button, bool down) {
	if (!Config::VrEnabled() || button == 0) {
		return;
	}
	std::lock_guard lock(g.mutex);
	Bindings();
	const int     index = MouseIndex(which);
	if (index < 0) {
		return;
	}
	const int     mouse_hand = MouseHand(static_cast<SDL_MouseID>(which));
	if (mouse_hand == -2) {
		return; // Third mouse or more: ignored.
	}
	const int     hand        = mouse_hand == -2 ? -1 : mouse_hand;
	// Press state is keyed by the SDL_MouseID and button, not the enumeration
	// index: indices shift when a device is removed and would release the wrong
	// entry. The index is kept only for binding matches.
	const uint64_t id        = static_cast<uint64_t>(static_cast<uint32_t>(which)) * 256 +
	                           button;
	auto& state                = g_mouse_buttons[id];
	state.index                = index;
	state.hand                 = hand;
	state.button               = button;
	state.down                 = down;
	state.ui                   = false;
	if (down) {
		state.down_at = SDL_GetTicks();
	} else {
		state.up_at = SDL_GetTicks();
	}
	if (!down) {
		RefreshUiButtons(state.entity);
		return;
	}
	// In two-mice mode each mouse owns its hand; otherwise the selected entity.
	Entity& target = hand >= 0 ? g.hands[hand] : SelectedEntity(g.mode);
	state.entity   = hand >= 0 ? hand : g.mode == Mode::LeftHand ? 0 : g.mode == Mode::RightHand ? 1 : -2;
	if (g.mode == Mode::Camera && hand < 0) {
		return; // Mouse buttons are hand inputs; the camera has none.
	}
	EnsureReady(target);
	const auto& bindings = Bindings();
	const BindTarget ui_target = hand >= 0
	    ? (hand == 0 ? (button == SDL_BUTTON_LEFT ? BindTarget::LeftPrimary :
	                                     button == SDL_BUTTON_RIGHT ? BindTarget::LeftSecondary :
	                                                              BindTarget::LeftGrip)
	                 : (button == SDL_BUTTON_LEFT ? BindTarget::RightPrimary :
	                                     button == SDL_BUTTON_RIGHT ? BindTarget::RightSecondary :
	                                                              BindTarget::RightGrip))
	    : (g.mode == Mode::LeftHand ? (button == SDL_BUTTON_LEFT ? BindTarget::LeftPrimary :
	                                     button == SDL_BUTTON_RIGHT ? BindTarget::LeftSecondary :
	                                                              BindTarget::LeftGrip)
	       : g.mode == Mode::RightHand ? (button == SDL_BUTTON_LEFT ? BindTarget::RightPrimary :
	                                     button == SDL_BUTTON_RIGHT ? BindTarget::RightSecondary :
	                                                              BindTarget::RightGrip)
	                                     : BindTarget::None);
	const bool ui_allowed = ui_target != BindTarget::None &&
	                        bindings.MouseBindingAllowed(ui_target, button, index);
	// A press only raises its ui button; releases recompute the aggregate so
	// overlapping presses on different mice stay correct.
	state.ui = ui_allowed;
	if (ui_allowed) {
		if (button == SDL_BUTTON_LEFT) {
			target.ui.primary = true;
		} else if (button == SDL_BUTTON_RIGHT) {
			target.ui.secondary = true;
		} else if (button == SDL_BUTTON_MIDDLE) {
			target.ui.grip = true;
		}
	}
}

void VirtualInputMouseRemoved(int which) {
	if (!Config::VrEnabled()) {
		return;
	}
	std::lock_guard lock(g.mutex);
	Bindings();
	// Entries pressed under the global mouse id (which == 0) cannot be tied to
	// a physical device; clear them too so a removed mouse cannot leave a
	// button held.
	const uint64_t which_key = static_cast<uint64_t>(static_cast<uint32_t>(which));
	for (auto it = g_mouse_buttons.begin(); it != g_mouse_buttons.end();) {
		const bool match = (it->first / 256) == which_key || (it->first / 256) == 0;
		if (!match) {
			++it;
			continue;
		}
		auto& state = it->second;
		if (state.down) {
			state.down  = false;
			state.up_at = SDL_GetTicks();
			RefreshUiButtons(state.entity);
		}
		it = g_mouse_buttons.erase(it);
	}
}

void VirtualInputMouseWheel(int which, float delta_x, float delta_y) {
	if (!Config::VrEnabled() || (delta_x == 0.0f && delta_y == 0.0f)) {
		return;
	}
	std::lock_guard lock(g.mutex);
	Bindings();
	const int index = MouseIndex(which);
	if (index < 0) {
		return;
	}
	const int hand = MouseHand(static_cast<SDL_MouseID>(which));
	if (hand == -2) {
		return;
	}
	Entity& target = hand >= 0 ? g.hands[hand] : SelectedEntity(g.mode);
	EnsureReady(target);
	// Camera mode wheels move up/down; hand modes rotate the wrist (roll).
	if (hand < 0 && g.mode == Mode::Camera) {
		ApplyDolly(target, 0.0f, delta_y);
	} else {
		constexpr float WRIST_ROLL_SPEED = 0.1f; // Radians per wheel notch.
		target.roll += delta_y * WRIST_ROLL_SPEED;
	}
}

} // namespace Libs::Vr

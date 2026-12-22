// Exercise production host input with deterministic gamepads and guest output.
#include <SDL3/SDL.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void Check(bool condition, const char* message) {
	if (!condition) {
		std::fprintf(stderr, "HostInputTests: %s\n", message);
		std::abort();
	}
}

std::array<Sint16, 2> physical_stick {};
std::array<int, 2>    guest_stick {128, 128};
uint32_t              guest_buttons = 0;
bool                  guest_touch   = false;
Uint64                now           = 1000;
Sint32                wait_timeout  = 0;
Uint32                queued_event  = 0;
int                   queue_scans   = 0;

struct Touch {
	bool  down;
	float x;
	float y;
	bool  click;
};
// Finger 1 of the host input controller.
std::vector<Touch> host_touches;
} // namespace

namespace Fake {
SDL_Gamepad* GetGamepadFromID(SDL_JoystickID id) {
	return id == 1 || id == 2 ? reinterpret_cast<SDL_Gamepad*>(static_cast<uintptr_t>(id))
	                          : nullptr;
}
Sint16 GetGamepadAxis(SDL_Gamepad*, SDL_GamepadAxis axis) {
	return physical_stick[axis == SDL_GAMEPAD_AXIS_LEFTY ? 1 : 0];
}
Uint64 GetTicks() {
	return now;
}
bool WaitEventTimeout(SDL_Event*, Sint32 timeout) {
	wait_timeout = timeout;
	return false;
}
bool HasEvent(Uint32 type) {
	queue_scans++;
	return type == queued_event;
}
bool HideCursor() {
	return true;
}
bool ShowCursor() {
	return true;
}
SDL_MouseButtonFlags GetMouseState(float* x, float* y) {
	*x = *y = 0.0f;
	return 0;
}
} // namespace Fake

#define SDL_GetGamepadFromID Fake::GetGamepadFromID
#define SDL_GetGamepadAxis   Fake::GetGamepadAxis
#define SDL_GetTicks         Fake::GetTicks
#define SDL_WaitEventTimeout Fake::WaitEventTimeout
#define SDL_HasEvent         Fake::HasEvent
#define SDL_HideCursor       Fake::HideCursor
#define SDL_ShowCursor       Fake::ShowCursor
#define SDL_GetMouseState    Fake::GetMouseState
#include "graphics/presentation/window/hostInput.cpp"
#undef SDL_GetGamepadFromID
#undef SDL_GetGamepadAxis
#undef SDL_GetTicks
#undef SDL_WaitEventTimeout
#undef SDL_HasEvent
#undef SDL_HideCursor
#undef SDL_ShowCursor
#undef SDL_GetMouseState

namespace Libs::Controller {
void SetButton(int id, uint32_t button, bool down) {
	if (id == 1) {
		guest_buttons = down ? guest_buttons | button : guest_buttons & ~button;
	}
}
void SetAxis(int id, Axis axis, int value) {
	if (id == 1 && (axis == Axis::LeftX || axis == Axis::LeftY)) {
		guest_stick[axis == Axis::LeftY ? 1 : 0] = value;
	}
}
void SetTouchPad(int id, int finger, bool down, float x, float y, bool click) {
	if (id == 1 && finger == 1) {
		guest_touch = down;
	}
	if (id == HOST_INPUT_CONTROLLER_ID && finger == 1) {
		host_touches.push_back({down, x, y, click});
	}
}
void SetRightStick(int, int, int) {}
void ResetInputState() {
	guest_buttons = 0;
	guest_stick   = {128, 128};
	guest_touch   = false;
}
void ToggleGyroEmulation(int) {}
void CycleSetting(Setting) {}
} // namespace Libs::Controller

namespace {
using namespace Libs::Graphics;
using namespace Libs::Controller;

struct Inputs {
	Inputs() {
		physical_stick = {};
		guest_stick    = {128, 128};
		guest_buttons  = 0;
		guest_touch    = false;
		HostInputInit(nullptr);
	}
	~Inputs() { HostInputShutdown(); }
};

void TestTouchPadStickHandoff() {
	Inputs inputs;
	physical_stick = {SDL_JOYSTICK_AXIS_MAX, SDL_JOYSTICK_AXIS_MIN};
	guest_stick    = {255, 0};
	HostInputToggleGamepadTouchPad(1);
	Check(guest_stick == std::array {128, 128}, "entering touchpad mode retained guest movement");
	PollGamepadTouchPad(1008);
	const auto cursor = GetHostInputTouchPadVisualState();
	Check(cursor.x > 0.5f && cursor.y < 0.5f,
	      "entering touchpad mode did not sample an already-held stick");
	Check(HostInputGamepadAxis(1, true, 127) && HostInputGamepadAxis(1, false, 127),
	      "touchpad mode did not capture stick releases");
	Check(guest_stick == std::array {128, 128}, "touchpad movement leaked to guest axes");
	// Sample current physical axes on exit even if an event was consumed elsewhere.
	physical_stick = {SDL_JOYSTICK_AXIS_MIN, SDL_JOYSTICK_AXIS_MAX};
	HostInputToggleGamepadTouchPad(1);
	Check(guest_stick == std::array {0, 255}, "leaving touchpad mode did not restore current axes");
	Check(!HostInputGamepadAxis(1, true, 127), "leaving touchpad mode retained stick capture");
}

void TestKeyboardSwitchesFromGamepadTouchPad() {
	Inputs inputs;
	physical_stick = {SDL_JOYSTICK_AXIS_MIN, SDL_JOYSTICK_AXIS_MAX};
	HostInputToggleGamepadTouchPad(1);
	Check(HostInputGamepadDrawButton(1, true) && guest_touch, "gamepad drawing did not start");
	HostInputKey(SDLK_F6, true);
	Check(GetHostInputTouchPadVisualState().enabled && !HostInputGamepadAxis(1, true, 127),
	      "F6 failed to switch from gamepad to mouse touchpad mode");
	Check(!guest_touch && guest_stick == std::array {0, 255},
	      "switching to mouse touchpad mode retained gamepad input capture");
	HostInputKey(SDLK_F6, false);
	HostInputKey(SDLK_F6, true);
	Check(!GetHostInputTouchPadVisualState().enabled, "F6 failed to disable mouse touchpad mode");
}

void TestIndependentTriggerEdges() {
	Inputs inputs;
	HostInputPadTrigger(2, true, 255);
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "an inactive pad suppressed the active trigger press");
	HostInputPadTrigger(2, true, 0);
	HostInputPadTrigger(1, true, 0);
	Check(guest_buttons == 0, "an inactive pad suppressed the active trigger release");
	HostInputPadTrigger(1, false, 255);
	HostInputPadTrigger(1, true, 255);
	HostInputPadTrigger(1, true, 0);
	Check(guest_buttons == PAD_BUTTON_CIRCLE, "left and right trigger edges were mixed");
	HostInputPadTrigger(1, false, 0);
	Check(guest_buttons == 0, "right trigger release was lost");
}

void TestTriggerLifecycleReset() {
	Inputs inputs;
	HostInputPadTrigger(1, true, 255);
	HostInputDisconnectGamepad(1);
	guest_buttons = 0;
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "disconnect retained a previous trigger press");
	HostInputShutdown();
	guest_buttons = 0;
	HostInputInit(nullptr);
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "shutdown retained a previous trigger press");
}

void TestRemapReleasesHeldInput() {
	Inputs inputs;
	physical_stick = {SDL_JOYSTICK_AXIS_MIN, SDL_JOYSTICK_AXIS_MAX};
	HostInputPadTrigger(1, true, 255);
	HostInputToggleGamepadTouchPad(1);
	Check(HostInputGamepadDrawButton(1, true) && guest_touch, "gamepad drawing did not start");
	HostInputRemapGamepad(1);
	Check(guest_buttons == 0 && !guest_touch && guest_stick == std::array {0, 255} &&
	          !HostInputGamepadAxis(1, true, 127),
	      "remap did not release held input or restore the current stick");
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "remap retained a previous trigger press");
}

// Runs one window loop iteration at time_ms and returns its event wait.
Sint32 WaitAt(Uint64 time_ms) {
	now = time_ms;
	SDL_Event event {};
	(void)HostInputWaitEvent(&event, 1000);
	return wait_timeout;
}

bool Near(float a, float b) {
	return std::abs(a - b) < 0.001f;
}

void TestTouchPadSwipes() {
	Inputs               inputs;
	constexpr std::array keys = {SDLK_U, SDLK_N, SDLK_B, SDLK_M};
	constexpr std::array dx   = {0.0f, 0.0f, -0.3f, 0.3f};
	constexpr std::array dy   = {-0.3f, 0.3f, 0.0f, 0.0f};
	for (std::size_t i = 0; i < keys.size(); i++) {
		host_touches.clear();
		now = 1000;
		HostInputKey(keys[i], true);
		HostInputKey(keys[i], false);
		Check(WaitAt(1000) == 8 && WaitAt(1200) == 8 && WaitAt(1201) == 1000,
		      "a swipe did not poll every 8 ms for 200 ms");
		const auto& t = host_touches;
		Check(t.size() == 3 && t[0].down && t[1].down && !t[2].down && !t[0].click && !t[1].click &&
		          !t[2].click,
		      "a swipe clicked or did not lift its finger after 200 ms");
		Check(Near(t[0].x, 0.5f - dx[i]) && Near(t[0].y, 0.5f - dy[i]) &&
		          Near(t[1].x, 0.5f + dx[i]) && Near(t[1].y, 0.5f + dy[i]),
		      "a swipe moved the wrong way");
	}
	host_touches.clear();
	now = 1000;
	HostInputKey(SDLK_U, true);
	WaitAt(1100);
	HostInputKey(SDLK_M, true);
	WaitAt(1100);
	Check(host_touches.size() == 3 && !host_touches[1].down && !host_touches[1].click &&
	          host_touches[2].down && Near(host_touches[2].x, 0.2f),
	      "a new swipe did not lift the unfinished one first");
}

void TestDisabledMappingTabs() {
	Config::ConfigOptions options;
	const auto south = InputMap::SourceFromButton(SDL_GAMEPAD_BUTTON_SOUTH);
	Config::Load(options);
	const InputMap defaults;
	Check(!defaults.Custom() && defaults.PadControl(south) == ControlFromName("Cross"),
	      "empty configuration lost its default mappings");
	options.keymap = {"Keyboard=Disabled"};
	Config::Load(options);
	const InputMap keyboard_disabled;
	Check(keyboard_disabled.Custom() && keyboard_disabled.FindKey(SDLK_J) == INVALID_CONTROL &&
	          keyboard_disabled.PadControl(south) == ControlFromName("Cross"),
	      "disabling keyboard mappings changed gamepad defaults or restored keyboard input");
	for (const auto& keymap: {Config::Keymap {"Pad=Disabled"},
	                          Config::Keymap {"Keyboard=Disabled", "Pad=Disabled"}}) {
		options.keymap = keymap;
		Config::Load(options);
		const InputMap disabled;
		Check(disabled.Custom() == (keymap.size() == 2),
		      "disabling gamepad mappings changed keyboard defaults");
		for (std::size_t source = 0; source < PAD_SOURCES.size(); source++) {
			Check(disabled.PadControl(source) == INVALID_CONTROL,
			      "a disabled gamepad mapping reverted to its default");
		}
	}
	options.keymap = {"Cross=J", "Pad:Circle=South"};
	Config::Load(options);
	const InputMap mapped;
	Check(mapped.Custom() && mapped.FindKey(SDLK_J) == ControlFromName("Cross") &&
	          mapped.PadControl(south) == ControlFromName("Circle"),
	      "explicit mappings no longer override defaults");
}
void TestPadChordHoldAndEdge() {
	const uint32_t guide_south = PadChordFromName("Guide+South");
	Check(guide_south == ((1u << SDL_GAMEPAD_BUTTON_GUIDE) | (1u << SDL_GAMEPAD_BUTTON_SOUTH)),
	      "a chord name did not select its buttons");
	Check(PadChordFromName("Back+Start+DpadUp") ==
	          ((1u << SDL_GAMEPAD_BUTTON_BACK) | (1u << SDL_GAMEPAD_BUTTON_START) |
	           (1u << SDL_GAMEPAD_BUTTON_DPAD_UP)),
	      "a custom chord did not select its buttons");
	Check(PadChordFromName("") == 0 && PadChordFromName("Guide+") == 0 &&
	          PadChordFromName("Guide+Cross") == 0 && PadChordFromName("Guide+LeftTrigger") == 0,
	      "an invalid chord name was accepted");

	PadChord quit(guide_south, 1000);
	Check(!quit.Update(1u << SDL_GAMEPAD_BUTTON_GUIDE, 0) && quit.Wait(0) == -1,
	      "a partial chord started the hold");
	Check(!quit.Update(guide_south, 100) && quit.Wait(600) == 500, "the hold did not start");
	Check(!quit.Update(guide_south, 1099), "the chord fired before 1 s");
	Check(quit.Update(guide_south | (1u << SDL_GAMEPAD_BUTTON_NORTH), 1100),
	      "the chord did not fire after 1 s with an extra button held");
	Check(!quit.Update(guide_south, 5000) && quit.Wait(5000) == -1, "a held chord fired twice");
	Check(!quit.Update(0, 5100) && !quit.Update(guide_south, 5200) &&
	          !quit.Update(1u << SDL_GAMEPAD_BUTTON_SOUTH, 6000) && !quit.Update(guide_south, 6100) &&
	          !quit.Update(guide_south, 7099) && quit.Update(guide_south, 7100),
	      "releasing before 1 s did not restart the hold");

	PadChord fullscreen(guide_south, 0);
	Check(fullscreen.Update(guide_south, 0) && !fullscreen.Update(guide_south, 10) &&
	          !fullscreen.Update(1u << SDL_GAMEPAD_BUTTON_GUIDE, 20) &&
	          fullscreen.Update(guide_south, 30),
	      "the toggle chord did not fire once per press");
}

void TestPadShortcuts() {
	Config::ConfigOptions options;
	options.gamepad_shortcuts_enabled = true;
	options.gamepad_fullscreen_chord  = "Back+Start";
	Config::Load(options);
	{
		Inputs inputs;
		now = 1000;
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_GUIDE, true);
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_SOUTH, true);
		Check(HostInputPollPadShortcut() == HostInputShortcut::None,
		      "quit fired on press instead of after 1 s");
		Check(WaitAt(1400) == 600, "the window loop would not wake when the quit hold ends");
		now = 1999;
		Check(HostInputPollPadShortcut() == HostInputShortcut::None, "quit fired before 1 s");
		Check(queue_scans == 0, "the event queue was searched with no quit hold due");
		now = 2000;
		Check(HostInputPollPadShortcut() == HostInputShortcut::Quit, "quit did not fire after 1 s");
		Check(HostInputPollPadShortcut() == HostInputShortcut::None, "quit fired twice");
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_SOUTH, false);
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_GUIDE, false);

		now = 3000;
		HostInputPadShortcutButton(3, SDL_GAMEPAD_BUTTON_GUIDE, true);
		HostInputPadShortcutButton(3, SDL_GAMEPAD_BUTTON_SOUTH, true);
		HostInputPadButton(3, SDL_GAMEPAD_BUTTON_SOUTH, true);
		Check(HostInputPollPadShortcut() == HostInputShortcut::None,
		      "quit fired on press instead of after 1 s");
		now = 3500;
		HostInputPadShortcutButton(3, SDL_GAMEPAD_BUTTON_SOUTH, false);
		now = 4100;
		Check(HostInputPollPadShortcut() == HostInputShortcut::None,
		      "a release that did not reach the guest left the quit hold running");
		HostInputPadButton(3, SDL_GAMEPAD_BUTTON_SOUTH, false);
		HostInputPadShortcutButton(3, SDL_GAMEPAD_BUTTON_GUIDE, false);

		now = 5000;
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_GUIDE, true);
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_SOUTH, true);
		Check(HostInputPollPadShortcut() == HostInputShortcut::None,
		      "quit fired on press instead of after 1 s");
		queued_event = SDL_EVENT_GAMEPAD_BUTTON_UP;
		now          = 6000;
		Check(HostInputPollPadShortcut() == HostInputShortcut::None,
		      "quit fired while a button release was still queued");
		Check(WaitAt(6000) == 0, "the window loop would not take the queued release at once");
		queued_event = 0;
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_SOUTH, false);
		Check(HostInputPollPadShortcut() == HostInputShortcut::None,
		      "a release queued before the deadline did not cancel the quit hold");
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_GUIDE, false);

		now = 7000;
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_GUIDE, true);
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_SOUTH, true);
		Check(HostInputPollPadShortcut() == HostInputShortcut::None,
		      "quit fired on press instead of after 1 s");
		queued_event = SDL_EVENT_GAMEPAD_REMOVED;
		now          = 8000;
		Check(HostInputPollPadShortcut() == HostInputShortcut::None,
		      "quit fired while a gamepad removal was still queued");
		queued_event = 0;
		Check(HostInputPollPadShortcut() == HostInputShortcut::Quit,
		      "quit did not fire once the queued event was not a chord release");
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_SOUTH, false);
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_GUIDE, false);

		HostInputPadButton(2, SDL_GAMEPAD_BUTTON_BACK, true);
		HostInputPadButton(2, SDL_GAMEPAD_BUTTON_START, true);
		Check(HostInputPollPadShortcut() == HostInputShortcut::None,
		      "guest forwarding alone started a chord");
		HostInputPadButton(2, SDL_GAMEPAD_BUTTON_START, false);
		HostInputPadButton(2, SDL_GAMEPAD_BUTTON_BACK, false);

		HostInputPadShortcutButton(2, SDL_GAMEPAD_BUTTON_BACK, true);
		HostInputPadShortcutButton(2, SDL_GAMEPAD_BUTTON_START, true);
		Check(HostInputPollPadShortcut() == HostInputShortcut::ToggleFullscreen,
		      "the custom fullscreen chord did not fire on press");
		Check(HostInputPollPadShortcut() == HostInputShortcut::None,
		      "the fullscreen chord repeated while held");
		HostInputPadShortcutButton(2, SDL_GAMEPAD_BUTTON_START, false);
		Check(HostInputPollPadShortcut() == HostInputShortcut::None,
		      "releasing the fullscreen chord fired it");
		HostInputDisconnectGamepad(2);
		HostInputPadShortcutButton(2, SDL_GAMEPAD_BUTTON_START, true);
		Check(HostInputPollPadShortcut() == HostInputShortcut::None,
		      "disconnect retained held chord buttons");
	}

	options.gamepad_shortcuts_enabled = false;
	Config::Load(options);
	{
		Inputs inputs;
		now = 1000;
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_GUIDE, true);
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_SOUTH, true);
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_BACK, true);
		HostInputPadShortcutButton(1, SDL_GAMEPAD_BUTTON_START, true);
		now = 3000;
		Check(HostInputPollPadShortcut() == HostInputShortcut::None,
		      "a disabled shortcut fired");
	}
}
} // namespace

int main() {
	Config::Initialize();
	Config::ConfigOptions options;
	options.keymap = {"Pad:Cross=LeftTrigger", "Pad:Circle=RightTrigger", "TouchPadMode=F6",
	                  "TouchPadSwipeUp=U",     "TouchPadSwipeDown=N",     "TouchPadSwipeLeft=B",
	                  "TouchPadSwipeRight=M"};
	Config::Load(options);
	TestTouchPadStickHandoff();
	TestKeyboardSwitchesFromGamepadTouchPad();
	TestIndependentTriggerEdges();
	TestTriggerLifecycleReset();
	TestRemapReleasesHeldInput();
	TestTouchPadSwipes();
	TestDisabledMappingTabs();
	TestPadChordHoldAndEdge();
	TestPadShortcuts();
	Config::Shutdown();
	return 0;
}

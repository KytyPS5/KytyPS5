// Exercise --input-script parsing and timing with a fake controller.
#include "graphics/presentation/window/scriptedInput.cpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
void Check(bool condition, const char* message) {
	if (!condition) {
		std::fprintf(stderr, "ScriptedInputTests: %s\n", message);
		std::abort();
	}
}

uint32_t                 buttons = 0;
std::array<int, 6>       axes {128, 128, 128, 128, 0, 0};
std::vector<std::string> changes;
} // namespace

namespace Libs::Controller {
void SetButton(int id, uint32_t button, bool down) {
	Check(id == HOST_INPUT_CONTROLLER_ID, "scripted input uses the host input controller");
	buttons = down ? buttons | button : buttons & ~button;
	changes.push_back((down ? "down " : "up ") + std::to_string(button));
}
void SetAxis(int id, Axis axis, int value) {
	Check(id == HOST_INPUT_CONTROLLER_ID, "scripted input uses the host input controller");
	axes[static_cast<int>(axis)] = value;
	changes.push_back("axis " + std::to_string(static_cast<int>(axis)) + "=" +
	                  std::to_string(value));
}
} // namespace Libs::Controller

namespace {
using namespace Libs::Graphics;
using namespace Libs::Controller;

void Reset() {
	buttons = 0;
	axes    = {128, 128, 128, 128, 0, 0};
	changes.clear();
	g_guest_flipped.store(false);
}

void TestRejectsWhatItCannotRead() {
	for (const char* script: {"cross", ":cross", "x:cross", "-1:cross", "1:jump", "1:cross*0",
	                          "1:cross*", "1:cross*2x", "1:cross,,2:circle", "1e9:cross"}) {
		Check(!ScriptedInputInit(script), script);
		Check(ScriptedInputPoll(0) == -1, "a rejected script leaves nothing to run");
	}
	Check(ScriptedInputInit(""), "an empty script is accepted");
	Check(ScriptedInputPoll(0) == -1, "an empty script runs nothing");
}

void TestWaitsForTheFirstFlip() {
	Reset();
	Check(ScriptedInputInit("0:cross"), "a press at 0 s");
	Check(ScriptedInputPoll(1000) == FIRST_FLIP_WAIT, "polls again soon before the first flip");
	Check(changes.empty(), "nothing is pressed before the first flip");
	ScriptedInputOnGuestFlip();
	Check(ScriptedInputPoll(5000) == static_cast<int>(PRESS_MS), "the release follows the press");
	Check(buttons == PAD_BUTTON_CROSS, "cross is held from the first flip");
	Check(ScriptedInputPoll(5000 + PRESS_MS) == -1, "the script ends after the release");
	Check(buttons == 0, "cross is released");
}

void TestRepeatedPressesAndOrder() {
	Reset();
	Check(ScriptedInputInit("2:circle,1.5:cross*2"), "two inputs out of order");
	ScriptedInputOnGuestFlip();
	Check(ScriptedInputPoll(0) == 1500, "waits for the earliest press");
	Check(ScriptedInputPoll(1500) == static_cast<int>(PRESS_MS), "first cross press");
	Check(ScriptedInputPoll(1650) == 350, "the circle press comes next");
	Check(ScriptedInputPoll(2000) == 100, "the second cross press comes next");
	Check(ScriptedInputPoll(2100) == 50, "the circle release comes next");
	Check(buttons == (PAD_BUTTON_CROSS | PAD_BUTTON_CIRCLE), "both held at once");
	Check(ScriptedInputPoll(10000) == -1, "a late poll applies everything left");
	Check(buttons == 0, "everything is released");
	const std::vector<std::string> expected {"down 16384", "up 16384", "down 8192",
	                                         "down 16384", "up 8192",  "up 16384"};
	Check(changes == expected, "presses and releases come in time order");
}

void TestSticksAndTriggers() {
	Reset();
	Check(ScriptedInputInit("1:lup*3,1:rright,2:r2"), "stick holds and a trigger");
	ScriptedInputOnGuestFlip();
	Check(ScriptedInputPoll(0) == 1000, "waits for the holds");
	Check(ScriptedInputPoll(1000) == 1000, "the next change is the right stick's release");
	Check(axes[static_cast<int>(Axis::LeftY)] == 32 && axes[static_cast<int>(Axis::RightX)] == 224,
	      "both sticks are pushed");
	Check(ScriptedInputPoll(2000) == static_cast<int>(PRESS_MS), "the trigger is pressed");
	Check(axes[static_cast<int>(Axis::RightX)] == 128,
	      "the right stick is centered after a second");
	Check(axes[static_cast<int>(Axis::TriggerRight)] == 255, "r2 is pulled");
	Check(ScriptedInputPoll(2150) == 1850, "r2 is released; the left stick waits");
	Check(axes[static_cast<int>(Axis::TriggerRight)] == 0, "r2 is let go");
	Check(axes[static_cast<int>(Axis::LeftY)] == 32, "the left stick is still pushed");
	Check(ScriptedInputPoll(4000) == -1, "the left stick is released after three seconds");
	Check(axes[static_cast<int>(Axis::LeftY)] == 128, "the left stick is centered");
}

void TestBackToBackAndOverlappingHolds() {
	Reset();
	// The second hold starts as the first ends, and is listed first.
	Check(ScriptedInputInit("1:lup,0:lup"), "two back-to-back stick holds");
	ScriptedInputOnGuestFlip();
	Check(ScriptedInputPoll(0) == 1000, "the first hold starts at once");
	Check(ScriptedInputPoll(1000) == 1000, "the second hold follows the first");
	Check(axes[static_cast<int>(Axis::LeftY)] == 32, "the stick stays pushed between the holds");
	Check(ScriptedInputPoll(2000) == -1, "both holds are over");
	Check(axes[static_cast<int>(Axis::LeftY)] == 128, "the stick is centered");

	Reset();
	Check(ScriptedInputInit("0:lup*3,1:ldown*3,0:cross,0.1:cross"), "overlapping holds");
	ScriptedInputOnGuestFlip();
	Check(ScriptedInputPoll(0) == 100, "the second cross press comes next");
	(void)ScriptedInputPoll(150);
	Check(buttons == PAD_BUTTON_CROSS, "cross stays down while its second press lasts");
	(void)ScriptedInputPoll(250);
	Check(buttons == 0, "cross is up after its last press");
	(void)ScriptedInputPoll(3000);
	Check(axes[static_cast<int>(Axis::LeftY)] == 224,
	      "the newer hold keeps the stick when the older one ends");
	Check(ScriptedInputPoll(4000) == -1, "both holds are over");
	Check(axes[static_cast<int>(Axis::LeftY)] == 128, "the stick is centered");
}

void TestHoldsEndIndependently() {
	// Each release ends its own hold: the short lup ends at 3 s while the long one and ldown are on.
	Reset();
	Check(ScriptedInputInit("0:lup*5,1:ldown*3,2:lup"), "three overlapping stick holds");
	ScriptedInputOnGuestFlip();
	(void)ScriptedInputPoll(0);
	(void)ScriptedInputPoll(3000);
	Check(axes[static_cast<int>(Axis::LeftY)] == 224, "the newest hold still on, ldown, is kept");
	(void)ScriptedInputPoll(4000);
	Check(axes[static_cast<int>(Axis::LeftY)] == 32, "the long lup is still on after ldown ends");
	Check(ScriptedInputPoll(5000) == -1, "every hold is over");
	Check(axes[static_cast<int>(Axis::LeftY)] == 128, "the stick is centered");

	Reset();
	Check(ScriptedInputInit("0:lup*3,1:ldown*3,1.5:lup"), "a short hold inside two longer ones");
	ScriptedInputOnGuestFlip();
	(void)ScriptedInputPoll(0);
	(void)ScriptedInputPoll(2500);
	Check(axes[static_cast<int>(Axis::LeftY)] == 224, "the short hold's end keeps ldown");

	// A press that starts as another ends is one continuous hold, with no release between.
	Reset();
	Check(ScriptedInputInit("0.15:cross,0:cross"), "back-to-back presses");
	ScriptedInputOnGuestFlip();
	(void)ScriptedInputPoll(0);
	(void)ScriptedInputPoll(150);
	Check(buttons == PAD_BUTTON_CROSS, "cross is still down");
	Check(ScriptedInputPoll(300) == -1 && buttons == 0, "cross is up after the second press");
	const std::vector<std::string> expected {"down 16384", "down 16384", "up 16384"};
	Check(changes == expected, "no release between the two presses");
}
} // namespace

int main() {
	TestRejectsWhatItCannotRead();
	TestWaitsForTheFirstFlip();
	TestRepeatedPressesAndOrder();
	TestSticksAndTriggers();
	TestBackToBackAndOverlappingHolds();
	TestHoldsEndIndependently();
	std::printf("ScriptedInputTests: passed\n");
	return 0;
}

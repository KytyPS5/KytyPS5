#include "graphics/presentation/window/scriptedInput.h"

#include "common/logging/log.h"
#include "libs/controller.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <string>
#include <vector>

namespace Libs::Graphics {

namespace {

using Controller::Axis;

struct Input {
	std::string_view name;
	uint32_t         button; // 0 for an axis
	Axis             axis;   // Axis::AxisMax for a button
	int              value;  // the axis while held
};

constexpr Input INPUTS[] = {
    {"cross", Controller::PAD_BUTTON_CROSS, Axis::AxisMax, 0},
    {"circle", Controller::PAD_BUTTON_CIRCLE, Axis::AxisMax, 0},
    {"square", Controller::PAD_BUTTON_SQUARE, Axis::AxisMax, 0},
    {"triangle", Controller::PAD_BUTTON_TRIANGLE, Axis::AxisMax, 0},
    {"options", Controller::PAD_BUTTON_OPTIONS, Axis::AxisMax, 0},
    {"touchpad", Controller::PAD_BUTTON_TOUCH_PAD, Axis::AxisMax, 0},
    {"up", Controller::PAD_BUTTON_UP, Axis::AxisMax, 0},
    {"down", Controller::PAD_BUTTON_DOWN, Axis::AxisMax, 0},
    {"left", Controller::PAD_BUTTON_LEFT, Axis::AxisMax, 0},
    {"right", Controller::PAD_BUTTON_RIGHT, Axis::AxisMax, 0},
    {"l1", Controller::PAD_BUTTON_L1, Axis::AxisMax, 0},
    {"r1", Controller::PAD_BUTTON_R1, Axis::AxisMax, 0},
    {"l3", Controller::PAD_BUTTON_L3, Axis::AxisMax, 0},
    {"r3", Controller::PAD_BUTTON_R3, Axis::AxisMax, 0},
    {"l2", 0, Axis::TriggerLeft, 255},
    {"r2", 0, Axis::TriggerRight, 255},
    {"lup", 0, Axis::LeftY, 32},
    {"ldown", 0, Axis::LeftY, 224},
    {"lleft", 0, Axis::LeftX, 32},
    {"lright", 0, Axis::LeftX, 224},
    {"rup", 0, Axis::RightY, 32},
    {"rdown", 0, Axis::RightY, 224},
    {"rleft", 0, Axis::RightX, 32},
    {"rright", 0, Axis::RightX, 224},
};

constexpr uint64_t PRESS_MS         = 150;
constexpr uint64_t PRESS_PERIOD_MS  = 600;
constexpr uint64_t STICK_MS         = 1000;
constexpr int      FIRST_FLIP_WAIT  = 10;
constexpr double   MAX_SECONDS      = 1.0e7;
constexpr uint32_t MAX_COUNT        = 10000;
constexpr int      AXIS_CENTER      = 128;
constexpr int      TRIGGER_RELEASED = 0;

bool IsStick(const Input& input) {
	return input.axis == Axis::LeftX || input.axis == Axis::LeftY || input.axis == Axis::RightX ||
	       input.axis == Axis::RightY;
}

struct Step {
	uint64_t     at_ms;
	const Input* input;
	bool         held;
	uint32_t     count;
	uint32_t     hold; // shared by a press and its release
};

struct Script {
	std::vector<Step> steps;
	size_t            next     = 0;
	bool              started  = false;
	uint64_t          start_ms = 0;
	// The holds on now, in press order: a control takes its newest one's value, else is released.
	std::vector<Step> held;
};

Script            g_script;
std::atomic<bool> g_guest_flipped {false};

bool Parse(std::string_view text, std::vector<Step>& steps) {
	uint32_t hold = 0;
	while (!text.empty()) {
		const auto comma = text.find(',');
		const auto item  = text.substr(0, comma);
		text = comma == std::string_view::npos ? std::string_view {} : text.substr(comma + 1);
		const auto colon = item.find(':');
		if (colon == std::string_view::npos || colon == 0) {
			return false;
		}
		const std::string seconds_text(item.substr(0, colon));
		char*             end     = nullptr;
		const double      seconds = std::strtod(seconds_text.c_str(), &end);
		if (end != seconds_text.c_str() + seconds_text.size() ||
		    !(seconds >= 0.0 && seconds < MAX_SECONDS)) {
			return false;
		}
		auto     name  = item.substr(colon + 1);
		uint32_t count = 1;
		if (const auto star = name.find('*'); star != std::string_view::npos) {
			const auto number = name.substr(star + 1);
			const auto [ptr, ec] =
			    std::from_chars(number.data(), number.data() + number.size(), count);
			if (ec != std::errc {} || ptr != number.data() + number.size() || count == 0 ||
			    count > MAX_COUNT) {
				return false;
			}
			name = name.substr(0, star);
		}
		const auto* input = std::ranges::find(INPUTS, name, &Input::name);
		if (input == std::end(INPUTS)) {
			return false;
		}
		const auto at = static_cast<uint64_t>(std::llround(seconds * 1000.0));
		if (IsStick(*input)) {
			steps.push_back({at, input, true, count, hold});
			steps.push_back({at + count * STICK_MS, input, false, count, hold++});
			continue;
		}
		for (uint32_t i = 0; i < count; i++) {
			steps.push_back({at + i * PRESS_PERIOD_MS, input, true, 1, hold});
			steps.push_back({at + i * PRESS_PERIOD_MS + PRESS_MS, input, false, 1, hold++});
		}
	}
	// Steps due at the same time are applied together (ScriptedInputPoll).
	std::stable_sort(steps.begin(), steps.end(),
	                 [](const Step& a, const Step& b) { return a.at_ms < b.at_ms; });
	return true;
}

bool SameControl(const Input& a, const Input& b) {
	return a.axis == Axis::AxisMax ? a.button == b.button : a.axis == b.axis;
}

// One step's change to the holds; presses are logged.
void Update(const Step& step, std::vector<Step>& held) {
	const auto& input = *step.input;
	if (!step.held) {
		std::erase_if(held, [&](const Step& h) { return h.hold == step.hold; });
		return;
	}
	held.push_back(step);
	if (IsStick(input)) {
		LOGF("Input script: %.1f s: %.*s for %u s\n", static_cast<double>(step.at_ms) / 1000.0,
		     static_cast<int>(input.name.size()), input.name.data(), step.count);
	} else {
		LOGF("Input script: %.1f s: %.*s\n", static_cast<double>(step.at_ms) / 1000.0,
		     static_cast<int>(input.name.size()), input.name.data());
	}
}

// A control's state from the holds on now: the newest one, else released.
void Publish(const Input& input, const std::vector<Step>& held) {
	const auto on = std::ranges::find_if(
	    held.rbegin(), held.rend(), [&](const Step& h) { return SameControl(*h.input, input); });
	if (input.axis == Axis::AxisMax) {
		Controller::SetButton(Controller::HOST_INPUT_CONTROLLER_ID, input.button,
		                      on != held.rend());
		return;
	}
	const int released = IsStick(input) ? AXIS_CENTER : TRIGGER_RELEASED;
	Controller::SetAxis(Controller::HOST_INPUT_CONTROLLER_ID, input.axis,
	                    on != held.rend() ? on->input->value : released);
}

} // namespace

bool ScriptedInputInit(std::string_view script) {
	g_script = {};
	if (!Parse(script, g_script.steps)) {
		g_script = {};
		return false;
	}
	if (!g_script.steps.empty()) {
		LOGF("Input script: %zu steps, starting at the game's first flip\n", g_script.steps.size());
	}
	return true;
}

void ScriptedInputOnGuestFlip() {
	if (!g_guest_flipped.load(std::memory_order_relaxed)) {
		g_guest_flipped.store(true, std::memory_order_release);
	}
}

int ScriptedInputPoll(uint64_t now_ms) {
	auto& script = g_script;
	if (script.next >= script.steps.size()) {
		return -1;
	}
	if (!script.started) {
		if (!g_guest_flipped.load(std::memory_order_acquire)) {
			return FIRST_FLIP_WAIT;
		}
		script.started  = true;
		script.start_ms = now_ms;
		LOGF("Input script: the game flipped its first frame; the script starts\n");
	}
	const uint64_t elapsed = now_ms - script.start_ms;
	// Steps due at one time change the holds, then each control they touch is set once (no blips).
	while (script.next < script.steps.size() && script.steps[script.next].at_ms <= elapsed) {
		const size_t first = script.next;
		const auto   at    = script.steps[first].at_ms;
		for (; script.next < script.steps.size() && script.steps[script.next].at_ms == at;
		     script.next++) {
			Update(script.steps[script.next], script.held);
		}
		for (size_t i = first; i < script.next; i++) {
			const auto& input = *script.steps[i].input;
			if (std::none_of(script.steps.begin() + first, script.steps.begin() + i,
			                 [&](const Step& step) { return SameControl(*step.input, input); })) {
				Publish(input, script.held);
			}
		}
	}
	if (script.next >= script.steps.size()) {
		return -1;
	}
	return static_cast<int>(std::min<uint64_t>(script.steps[script.next].at_ms - elapsed, INT_MAX));
}

} // namespace Libs::Graphics

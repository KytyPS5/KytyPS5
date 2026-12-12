// Exercise the --frame-rate-log window math with synthetic flip times.
#include "graphics/presentation/frameRateLog.cpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace Libs::Graphics;
using namespace std::chrono_literals;

void Check(bool condition, const char* message) {
	if (!condition) {
		std::fprintf(stderr, "FrameRateLogTests: %s\n", message);
		std::abort();
	}
}

bool Near(double a, double b) {
	return std::abs(a - b) < 0.01;
}

void TestSteadyFrames() {
	FrameRateWindow   window(5s);
	Clock::time_point now {1s};
	Check(!window.Record(now), "the first flip starts the window");
	std::optional<FrameRateReport> report;
	for (int i = 1; i <= 125; i++) {
		now += 40ms;
		report = window.Record(now);
		Check(report.has_value() == (i == 125), "one report when the interval is over");
	}
	Check(report->flips == 125 && Near(report->seconds, 5.0), "125 frames in 5 s");
	Check(Near(report->fps, 25.0) && Near(report->low_fps, 25.0), "a steady 25 fps");
	Check(Near(report->slowest_ms, 40.0), "the slowest frame is 40 ms");
	now += 40ms;
	Check(!window.Record(now), "the next window starts empty");
}

void TestSlowFramesAndStalls() {
	FrameRateWindow   window(2s);
	Clock::time_point now {1s};
	Check(!window.Record(now), "the first flip starts the window");
	// 30 fast frames, three slow ones, then a 1.2 s stall ends the window.
	for (int i = 0; i < 30; i++) {
		now += 20ms;
		Check(!window.Record(now), "still in the window");
	}
	for (int i = 0; i < 3; i++) {
		now += 100ms;
		Check(!window.Record(now), "still in the window");
	}
	now += 1200ms;
	const auto report = window.Record(now);
	Check(report.has_value() && report->flips == 34 && Near(report->seconds, 2.1),
	      "34 frames in 2.1 s");
	Check(Near(report->slowest_ms, 1200.0), "the stall is the slowest frame");
	Check(Near(report->low_fps, 1000.0 / 1200.0),
	      "the 1% low is the stall with fewer than 100 frames");
}
} // namespace

int main() {
	TestSteadyFrames();
	TestSlowFramesAndStalls();
	std::printf("FrameRateLogTests: passed\n");
	return 0;
}

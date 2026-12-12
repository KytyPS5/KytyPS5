#include "graphics/presentation/frameRateLog.h"

#include "common/emulatorConfig.h"
#include "common/logging/log.h"

#include <algorithm>
#include <chrono>
#include <fmt/format.h>
#include <mutex>
#include <optional>
#include <vector>

namespace Libs::Graphics {

namespace {

using Clock = std::chrono::steady_clock;

struct FrameRateReport {
	double   seconds    = 0.0;
	uint32_t flips      = 0;
	double   fps        = 0.0;
	double   low_fps    = 0.0; // From the 99th percentile frame time.
	double   slowest_ms = 0.0;
};

// Frame times between flips, reported once per interval. A stall shows up as a slow frame in
// the interval of the flip that ends it.
class FrameRateWindow {
public:
	explicit FrameRateWindow(Clock::duration interval): m_interval(interval) {}

	std::optional<FrameRateReport> Record(Clock::time_point now) {
		if (m_last_flip == Clock::time_point {}) {
			m_last_flip    = now;
			m_window_start = now;
			return std::nullopt;
		}
		m_frame_ms.push_back(std::chrono::duration<double, std::milli>(now - m_last_flip).count());
		m_last_flip = now;
		if (now - m_window_start < m_interval) {
			return std::nullopt;
		}
		FrameRateReport report;
		report.seconds    = std::chrono::duration<double>(now - m_window_start).count();
		report.flips      = static_cast<uint32_t>(m_frame_ms.size());
		report.fps        = report.flips / report.seconds;
		report.slowest_ms = *std::ranges::max_element(m_frame_ms);
		const auto low =
		    m_frame_ms.begin() + static_cast<std::ptrdiff_t>(m_frame_ms.size() * 99 / 100);
		std::nth_element(m_frame_ms.begin(), low, m_frame_ms.end());
		report.low_fps = 1000.0 / *low;
		m_frame_ms.clear();
		m_window_start = now;
		return report;
	}

private:
	Clock::duration     m_interval;
	Clock::time_point   m_last_flip {};
	Clock::time_point   m_window_start {};
	std::vector<double> m_frame_ms;
};

} // namespace

void FrameRateLogRecordFlip() noexcept {
	static const uint32_t interval = Config::GetFrameRateLogInterval();
	if (interval == 0) {
		return;
	}
	static std::mutex      mutex;
	static FrameRateWindow window {std::chrono::seconds(interval)};
	std::scoped_lock       lock(mutex);
	if (const auto report = window.Record(Clock::now())) {
		// Asked for with --frame-rate-log, so shown whatever --printf-direction says.
		Log::WriteToConsoleAndLog(fmt::format(
		    "Frame rate: {:.1f} fps ({} frames in {:.1f} s), 1% low {:.1f} fps, slowest frame "
		    "{:.1f} ms\n",
		    report->fps, report->flips, report->seconds, report->low_fps, report->slowest_ms));
	}
}

} // namespace Libs::Graphics

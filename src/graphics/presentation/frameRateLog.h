#ifndef KYTY_GRAPHICS_PRESENTATION_FRAME_RATE_LOG_H_
#define KYTY_GRAPHICS_PRESENTATION_FRAME_RATE_LOG_H_

#include <cstdint>

namespace Libs::Graphics {

// --frame-rate-log <seconds>: every that many seconds, log the game's frame rate from its
// main-bus flips, with the 1% low and the slowest frame, so a scripted run leaves numbers to
// compare. Unlike the performance panel it draws nothing, so frame dumps stay clean.
void FrameRateLogRecordFlip() noexcept;

} // namespace Libs::Graphics

#endif /* KYTY_GRAPHICS_PRESENTATION_FRAME_RATE_LOG_H_ */

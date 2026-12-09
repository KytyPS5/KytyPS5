#ifndef KYTY_GRAPHICS_PRESENTATION_WINDOW_SCRIPTED_INPUT_H_
#define KYTY_GRAPHICS_PRESENTATION_WINDOW_SCRIPTED_INPUT_H_

#include <cstdint>
#include <string_view>

namespace Libs::Graphics {

// --input-script "<seconds>:<input>[*<count>],...": controller input for unattended runs, such as
// getting from a title screen into a save with nobody at the keyboard. The seconds count from the
// game's first flip, so one script fits slow and fast starts.
//   Buttons: cross circle square triangle options touchpad up down left right l1 r1 l2 r2 l3 r3.
//   A press holds the button 150 ms; a count presses it that many times, 600 ms apart.
//   Sticks: lup ldown lleft lright rup rdown rleft rright. The stick is held three quarters of the
//   way for a second per count ("90:lup*3" walks forward for 3 s).
// False for a script it cannot read; nothing is scripted then.
[[nodiscard]] bool ScriptedInputInit(std::string_view script);
// The game flipped a frame: the script's clock starts at the first.
void ScriptedInputOnGuestFlip();
// Applies the input that is due; returns the milliseconds until the next change, or -1 when
// nothing is left. The window's event loop calls it.
[[nodiscard]] int ScriptedInputPoll(uint64_t now_ms);

} // namespace Libs::Graphics

#endif /* KYTY_GRAPHICS_PRESENTATION_WINDOW_SCRIPTED_INPUT_H_ */

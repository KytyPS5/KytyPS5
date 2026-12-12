# Unattended runs

These options let a game run with nobody watching and still report what it drew, how fast it
ran, and where it stopped. Use them to reproduce a bug report the same way every time, to compare
two builds, or to bisect a regression.

## Emulator options

| Option | Effect |
| --- | --- |
| `--frame-dump-folder <path>` | Saves what the window shows (the game's image, without the emulator's own overlay) as `frame_<seconds>.bmp` every `--frame-dump-interval` seconds (default 15), counted from when the window opens. The frame is read back from the GPU, so this works without a visible window. SDR output only. Files of the same name from an earlier run in the folder are replaced. |
| `--input-script <script>` | Plays controller input on a schedule, counted from the game's first frame. |
| `--frame-rate-log <seconds>` | Logs the game's frame rate at that interval. |

The frame-rate lines are always printed. The log is otherwise silent by default; add
`--printf-direction Console` (or `File` with `--printf-output-file`) to see the other lines:

```text
Frame dump: wrote _Runs/frames/frame_0030.bmp (3840x2160, presented frame 1521)
Input script: 30.0 s: cross
Frame rate: 24.4 fps (122 frames in 5.0 s), 1% low 18.2 fps, slowest frame 70.1 ms
```

### Input scripts

A script is a comma-separated list of `<seconds>:<input>[*<count>]`. The clock starts at the
game's first flip (within 10 ms), so the same script fits slow and fast starts.

- Buttons: `cross circle square triangle options touchpad up down left right l1 r1 l2 r2 l3 r3`.
  A press holds the button for 150 ms; `*3` presses it three times, 600 ms apart.
- Sticks: `lup ldown lleft lright rup rdown rleft rright`. The stick is held three quarters of the
  way for one second per count, so `90:lup*3` walks forward for 3 s.

For example, `40:cross,45:cross*2,60:lup*4,65:rright*2` presses cross at 40 s, cross twice at
45 s, walks forward from 60 s, and turns the camera right from 65 s.

A script the emulator cannot read stops it at startup with `invalid --input-script`.

## tools/run_game.py

The script starts the emulator with these options, stops it after a set time, and prints a
summary. It needs Python 3.6 or later and nothing else.

```bash
python3 tools/run_game.py --emulator _Build/linux/install/kyty_emulator \
    --game "/games/ExampleGame" --seconds 180 --input "40:cross,45:cross" --offscreen
```

```powershell
python tools\run_game.py --emulator _Build\windows\install\kyty_emulator.exe `
    --game "D:\Games\ExampleGame" --seconds 180 --input "40:cross,45:cross"
```

```text
Exited after 54.2 s with code 65.
Fatal Error: Error: condition (...) is true in .../pipelineCache.cpp:385
Frame rate: 40.6 fps average over 10 intervals, lowest interval 14.3 fps, lowest 1% low 12.0 fps, slowest frame 83.4 ms
Input: played 1 scripted input(s).
Frames: 6 saved, last _Runs/ExampleGame-20261209-141500/frames/frame_0050.bmp
Log: _Runs/ExampleGame-20261209-141500/emulator.log
```

Each run gets a folder under `_Runs` (or `--out`) with the full log, the frames and
`summary.txt`. The exit code is 0 only when the game ran for the whole time. Pass more emulator
options after `--`, for example `-- --shader-cache`.

`--offscreen` runs without a window through SDL's offscreen video driver, which needs the Vulkan
driver's `VK_EXT_headless_surface`. Where the driver lacks it, leave `--offscreen` out and let the
window open; the frame dumps work either way, even with the window covered.

To compare two builds, run the same game, script and duration with each and compare the
frame-rate lines and the frames. Frame dumps count from when the window opens, but input scripts
count from the game's first frame: if one build takes longer to get there, its frames with the same
number show an earlier point of the script. Compare frames by what they show, or offset the numbers
by the difference in start-up time.

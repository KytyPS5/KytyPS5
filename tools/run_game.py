#!/usr/bin/env python3
"""Run a game unattended for a fixed time and summarize what happened.

Starts kyty_emulator with frame dumps, the frame-rate log and an optional input script, keeps its
output in a run folder, stops it after --seconds, and prints whether it crashed, its frame rate,
and the frames it saved. See docs/unattended-runs.md.
"""

import argparse
import datetime
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

FRAME_RATE = re.compile(r"Frame rate: ([\d.]+) fps .*1% low ([\d.]+) fps, slowest frame ([\d.]+) ms")
FATAL = re.compile(r"^--- (Fatal Error|Error) ---")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--emulator", required=True, type=Path, help="kyty_emulator executable")
    parser.add_argument("--game", required=True, help="game folder, ELF or .zar, as for --game")
    parser.add_argument("--seconds", type=float, default=120, help="stop after this long (default 120)")
    parser.add_argument("--input", help='input script, e.g. "30:cross,45:lup*3" (see the doc)')
    parser.add_argument("--dump-every", type=int, default=15, help="seconds between frame dumps (default 15)")
    parser.add_argument("--fps-every", type=int, default=5, help="seconds between frame-rate lines (default 5)")
    parser.add_argument("--out", type=Path, help="run folder (default _Runs/<game>-<time>)")
    parser.add_argument("--offscreen", action="store_true",
                        help="no window: SDL's offscreen video driver and dummy audio")
    parser.add_argument("extra", nargs="*", help="more emulator options, after --")
    args = parser.parse_args()
    if not (math.isfinite(args.seconds) and args.seconds > 0):
        parser.error("--seconds must be a positive number")
    return args


def stop(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        process.terminate()
    else:
        process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def summarize(log_path, frames_dir, outcome):
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    summary = [outcome]
    for i, line in enumerate(lines[:-1]):
        if FATAL.match(line):
            summary.append(f"{line.strip('- ')}: {lines[i + 1].strip()}")
    rates = [tuple(map(float, match.groups())) for match in map(FRAME_RATE.search, lines) if match]
    if rates:
        fps = [rate[0] for rate in rates]
        summary.append(
            f"Frame rate: {sum(fps) / len(fps):.1f} fps average over {len(fps)} intervals, "
            f"lowest interval {min(fps):.1f} fps, lowest 1% low {min(rate[1] for rate in rates):.1f} fps, "
            f"slowest frame {max(rate[2] for rate in rates):.1f} ms"
        )
    else:
        summary.append("Frame rate: no measurements (the run ended before one --fps-every interval, or it is 0).")
    inputs = sum("Input script: " in line and " s: " in line for line in lines)
    if inputs:
        summary.append(f"Input: played {inputs} scripted input(s).")
    frames = sorted(frames_dir.glob("frame_*.bmp"), key=lambda frame: int(frame.stem[6:]))
    summary.append(f"Frames: {len(frames)} saved" + (f", last {frames[-1]}" if frames else ""))
    summary.append(f"Log: {log_path}")
    return "\n".join(summary)


def main():
    args = parse_args()
    emulator = args.emulator.resolve()
    if not emulator.is_file():
        sys.exit(f"no emulator at {emulator}")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = (args.out or Path("_Runs") / f"{Path(args.game).stem}-{stamp}").resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} already holds files; give --out an empty or new folder")
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    log_path = out / "emulator.log"

    # The emulator runs in its own folder, so a relative game path is prefixed with this one, as
    # given (symlinks and ".." keep their meaning: the game's folder is what the emulator mounts).
    game = args.game
    if not os.path.isabs(game) and Path(game).exists():
        game = os.path.join(os.getcwd(), game)
    command = [str(emulator), "--game", game, "--printf-direction", "Console",
               "--frame-dump-folder", str(frames_dir), "--frame-dump-interval", str(args.dump_every),
               "--frame-rate-log", str(args.fps_every)]
    if args.input:
        command += ["--input-script", args.input]
    command += args.extra
    environment = dict(os.environ)
    if args.offscreen:
        environment.update(SDL_VIDEO_DRIVER="offscreen", SDL_AUDIO_DRIVER="dummy")

    print(f"Running {Path(args.game).name} for {args.seconds:.0f} s into {out}", flush=True)
    start = time.monotonic()
    with open(log_path, "wb") as log:
        # The emulator finds its assets next to itself.
        process = subprocess.Popen(command, cwd=emulator.parent, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT)
        full_run = False
        try:
            code = process.wait(timeout=args.seconds)
            outcome = f"Exited after {time.monotonic() - start:.1f} s with code {code}."
        except subprocess.TimeoutExpired:
            full_run = True
            outcome = f"Ran the full {args.seconds:.0f} s."
        except KeyboardInterrupt:
            outcome = f"Stopped by hand after {time.monotonic() - start:.1f} s."
        stop(process)

    summary = summarize(log_path, frames_dir, outcome)
    (out / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0 if full_run else 1


if __name__ == "__main__":
    sys.exit(main())

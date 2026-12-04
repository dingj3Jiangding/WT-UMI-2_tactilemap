"""Render a recorded run (trajectory.npz) to a high-frame-rate MP4.

Example:
    MUJOCO_GL=egl python scripts/render_video.py runs/demo                 # runs/demo/probe_1080p60.mp4
    MUJOCO_GL=egl python scripts/render_video.py runs/demo --fps 120 --speed 0.5 --output slowmo.mp4
    # a run on the read-only PACE mount: write the video somewhere local
    MUJOCO_GL=egl python scripts/render_video.py runs/pace_mount/probe_123 --output runs/probe_123.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from tactile_map.eval.index import build_index
from tactile_map.eval.video import VideoComposer, write_video
from tactile_map.sim.recording import Trajectory
from tactile_map.sim.rig import build_model
from tactile_map.sim.tunnel import load_static_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run directory written by run_scripted_probe.py")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed; 0.5 = half-speed slow motion")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--crf", type=int, default=18, help="x264 quality, lower is better (18 is visually lossless)")
    parser.add_argument("--output", help="MP4 path (default: <run>/probe_<height>p<fps>.mp4)")
    args = parser.parse_args()

    run = Path(args.run)
    manifest = json.loads((run / "manifest.json").read_text())
    trajectory = Trajectory(run / "trajectory.npz")
    model = build_model(load_static_scene(manifest["scene"]))
    composer = VideoComposer(model, trajectory, args.width, args.height,
                             stop_force_n=manifest["settings"]["stop_force_n"])
    output = Path(args.output) if args.output else run / f"probe_{args.height}p{args.fps}.mp4"
    started = time.time()

    def progress(done, total):
        if done % 100 == 0 or done == total:
            print(f"\rframe {done}/{total}  {done / (time.time() - started):5.1f} fps", end="", file=sys.stderr)

    frames = write_video(composer, output, fps=args.fps, speed=args.speed, crf=args.crf, progress=progress)
    print(f"\nwrote {output}: {frames} frames, {frames / args.fps:.1f} s at {args.fps} fps")
    try:
        build_index(run.parent)  # refresh has_video / size_mb
    except OSError as error:  # e.g. a read-only sshfs mount of PACE runs
        print(f"index not updated ({error})")


if __name__ == "__main__":
    main()

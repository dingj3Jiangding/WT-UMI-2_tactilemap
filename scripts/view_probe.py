"""Replay a recorded run in the native MuJoCo viewer (needs a display; do not set MUJOCO_GL=egl).

Example:
    python scripts/view_probe.py runs/demo
    python scripts/view_probe.py runs/demo --speed 0.5

Keys: Space pause/resume, Right/Left jump 1 s, Up/Down double/halve speed,
Backspace restart, M show/hide map cells. Mouse: left-drag rotate, right-drag
pan, scroll zoom (standard MuJoCo viewer controls).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tactile_map.eval.viewer import replay
from tactile_map.sim.recording import Trajectory
from tactile_map.sim.rig import build_model
from tactile_map.sim.tunnel import load_static_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run directory written by run_scripted_probe.py")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--no-loop", action="store_true", help="stop at the end instead of looping")
    args = parser.parse_args()
    run = Path(args.run)
    manifest = json.loads((run / "manifest.json").read_text())
    model = build_model(load_static_scene(manifest["scene"]))
    replay(model, Trajectory(run / "trajectory.npz"), speed=args.speed, loop=not args.no_loop)


if __name__ == "__main__":
    main()

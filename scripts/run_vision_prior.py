"""Build the visual prior for a scene: head-camera capture of the kneeling G1, then rgbd2voxel reconstruction.

Example:
    MUJOCO_GL=egl python scripts/run_vision_prior.py --output runs/vision_low_tunnel
    python scripts/run_scripted_probe.py --output runs/probe_with_vision \\
        --occupancy runs/vision_low_tunnel/reconstruction/occupancy.npz

Output: capture/ (rgbd2voxel RGB-D sequence with robot pixels masked), run_config.yaml,
reconstruction/ (rgbd2voxel: mesh.ply, occupancy.npz, metrics.json, held-out renders),
vision_summary.json and capture_preview.png.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from tactile_map.map import TactileVoxelMap
from tactile_map.sim.tunnel import load_static_scene, occupied_ground_truth
from tactile_map.vision.capture import capture_sequence, scene_sha256
from tactile_map.vision.reconstruct import reconstruct
from wtumi_recon.occupancy import FREE, OCCUPIED, UNKNOWN
from wtumi_recon.sequence import RGBDSequence

ROOT = Path(__file__).resolve().parents[1]


def _preview(manifest, path, columns=4):
    sequence = RGBDSequence(manifest)
    tiles = []
    for view in sequence.views:
        rgb, depth = sequence.read(view["id"])
        tile = Image.fromarray(rgb).resize((320, 240))
        tiles.append(tile)
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 320, rows * 240), (255, 255, 255))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % columns) * 320, (i // columns) * 240))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default=str(ROOT / "scenes" / "low_tunnel"),
                        help="what the camera sees (may differ from the scene used for touch)")
    parser.add_argument("--output", required=True, help="new directory; an existing one is never overwritten")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    scene = load_static_scene(args.scene)
    capture = capture_sequence(scene, output / "capture", progress=lambda m: print(m, flush=True))
    _preview(capture.manifest, output / "capture_preview.png")
    occupancy = reconstruct(scene, capture.manifest, output / "reconstruction", output / "run_config.yaml")

    tmap = TactileVoxelMap.from_occupancy(occupancy)
    if not tmap.spec.matches(scene.grid):
        raise SystemExit("rgbd2voxel grid does not match the scene grid")
    state = tmap.state
    truth = occupied_ground_truth(scene.grid, scene.boxes)
    # Interior of the tunnel: cells that are free in reality and within the walls/floor/ceiling extents.
    lo, hi = np.array([-0.57, -0.8, 0.0]), np.array([0.57, 2.4, 1.05])
    centers = scene.grid.center(np.indices(scene.grid.shape).reshape(3, -1).T).reshape(*scene.grid.shape, 3)
    interior = ((centers > lo) & (centers < hi)).all(axis=-1) & ~truth
    summary = {
        "scene": str(Path(scene.path).resolve()), "scene_sha256": scene_sha256(scene),
        "occupancy": str(occupancy.resolve()),
        "frames": capture.frames,
        "grid_cells": int(state.size),
        "visual_free_cells": int((state == FREE).sum()), "visual_occupied_cells": int((state == OCCUPIED).sum()),
        "tunnel_air_cells": int(interior.sum()),
        "tunnel_air_seen_free": int((interior & (state == FREE)).sum()),
        "tunnel_air_unknown": int((interior & (state == UNKNOWN)).sum()),
        "visual_free_inside_truth": int(((state == FREE) & truth).sum()),
        "elapsed_s": round(time.time() - started, 2),
    }
    (output / "vision_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    seen = summary["tunnel_air_seen_free"] / max(summary["tunnel_air_cells"], 1)
    print(json.dumps({k: v for k, v in summary.items() if k != "frames"}, indent=2))
    print(f"tunnel air seen free by vision: {seen:.1%}; occupancy for touch: {occupancy}")


if __name__ == "__main__":
    main()

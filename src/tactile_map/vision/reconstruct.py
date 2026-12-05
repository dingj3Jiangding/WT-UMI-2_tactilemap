"""Reconstruct a captured sequence with rgbd2voxel (TSDF mesh, held-out evaluation, occupancy).

rgbd2voxel is used unmodified through its schema-3 run config. The grid is the
scene's ``reconstruction``/``occupancy`` block, so ``occupancy.npz`` lines up
cell-for-cell with the tactile layer of the same scene.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from ..sim.tunnel import StaticScene


def write_run_config(scene: StaticScene, manifest_path, config_path) -> Path:
    rec, occ = scene.config["reconstruction"], scene.config["occupancy"]
    config = {
        "schema_version": 3,
        "source": {"type": "rgbd_sequence",
                   "manifest": os.path.relpath(Path(manifest_path).resolve(), Path(config_path).resolve().parent)},
        "reconstruction": {"backend": "uniform", "origin_m": list(rec["origin_m"]),
                           "volume_length_m": float(rec["volume_length_m"]), "resolution": int(rec["resolution"]),
                           "sdf_trunc_m": float(rec["sdf_trunc_m"])},
        "occupancy": {"enabled": True, "resolution": int(occ["resolution"]), "pixel_stride": int(occ["pixel_stride"])},
        "evaluation": {"depth_tolerance_m": float(scene.config["evaluation"]["depth_tolerance_m"])},
    }
    path = Path(config_path)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def reconstruct(scene: StaticScene, manifest_path, output_dir, config_path) -> Path:
    """Run rgbd2voxel on the sequence; returns the path of its ``occupancy.npz``."""
    from wtumi_recon.pipeline import run_reconstruction

    config = write_run_config(scene, manifest_path, config_path)
    run_reconstruction(config, Path(output_dir))
    occupancy = Path(output_dir) / "occupancy.npz"
    if not occupancy.exists():
        raise RuntimeError(f"rgbd2voxel did not write {occupancy}")
    return occupancy

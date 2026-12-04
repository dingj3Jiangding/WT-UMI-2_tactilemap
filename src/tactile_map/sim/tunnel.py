"""Static scene geometry from an rgbd2voxel scene.yaml: mjlab entity and ground truth.

The YAML is the single source of truth for the environment shared by visual
capture (rgbd2voxel), tactile simulation and evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from wtumi_recon.scene_bundle import load_scene_config

from ..map.voxel_map import GridSpec

TUNNEL_BODY = "environment"


@dataclass(frozen=True)
class Box:
    """Axis-aligned box: centre and full size in metres (rgbd2voxel convention)."""

    name: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    rgba: tuple[float, float, float, float]

    @property
    def low(self):
        return np.asarray(self.center) - np.asarray(self.size) / 2

    @property
    def high(self):
        return np.asarray(self.center) + np.asarray(self.size) / 2


@dataclass(frozen=True)
class StaticScene:
    path: str
    boxes: tuple[Box, ...]
    grid: GridSpec
    config: dict


def load_static_scene(ref) -> StaticScene:
    cfg = load_scene_config(str(Path(ref)))
    boxes = []
    for obj in cfg["environment"]["objects"]:
        if obj["type"] != "box":
            raise ValueError(f"{obj['name']}: only box objects are supported for tactile simulation")
        if any(abs(v) > 1e-9 for v in obj["euler_degrees"]):
            raise ValueError(f"{obj['name']}: rotated boxes are not supported yet")
        boxes.append(Box(obj["name"], tuple(obj["position_m"]), tuple(obj["size_m"]), tuple(obj["color_rgba"])))
    if cfg["environment"]["doors"]:
        raise ValueError("doors are not supported for tactile simulation")
    return StaticScene(cfg["_path"], tuple(boxes), GridSpec.from_scene_config(cfg), cfg)


def environment_spec(boxes) -> mujoco.MjSpec:
    """One fixed body holding every box in geom group 0 (seen by tactile rays)."""
    spec = mujoco.MjSpec()
    # Visual only: a tiled floor texture and lights inside the tunnel (no effect on physics).
    spec.add_texture(name="tiles", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.62, 0.64, 0.67], rgb2=[0.52, 0.54, 0.58], width=256, height=256)
    floor_material = spec.add_material(name="floor_tiles", texrepeat=[8, 16], reflectance=0.05)
    floor_material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    spec.worldbody.add_light(name="tunnel_key", pos=[0.45, -0.6, 0.95], dir=[-0.3, 0.8, -0.55],
                             diffuse=[0.55, 0.55, 0.55], castshadow=True, cutoff=70)
    spec.worldbody.add_light(name="tunnel_fill", pos=[-0.3, 1.5, 0.8], dir=[0.2, -0.8, -0.4],
                             diffuse=[0.3, 0.3, 0.32], castshadow=False, cutoff=80)
    body = spec.worldbody.add_body(name=TUNNEL_BODY)
    for box in boxes:
        geom = body.add_geom(name=box.name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(box.center),
                             size=list(np.asarray(box.size) / 2), rgba=list(box.rgba), group=0,
                             contype=1, conaffinity=1, friction=[1.0, 0.005, 0.0001])
        if box.name == "floor":
            geom.material = "floor_tiles"
            geom.rgba = [1, 1, 1, 1]
    return spec


def occupied_ground_truth(grid: GridSpec, boxes) -> np.ndarray:
    """Cells whose volume overlaps any box with positive measure."""
    occupied = np.zeros(grid.shape, dtype=bool)
    edges = grid.origin[:, None] + np.arange(grid.resolution + 1)[None] * grid.voxel_size_m
    for box in boxes:
        ranges = []
        for axis in range(3):
            low_edge, high_edge = edges[axis, :-1], edges[axis, 1:]
            overlap = (high_edge > box.low[axis]) & (low_edge < box.high[axis])
            ranges.append(overlap)
        occupied |= ranges[0][:, None, None] & ranges[1][None, :, None] & ranges[2][None, None, :]
    return occupied


def distance_to_boxes(points, boxes) -> np.ndarray:
    """Unsigned distance from each point to the nearest box surface (0 inside)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    best = np.full(len(points), np.inf)
    for box in boxes:
        outside = np.maximum(np.maximum(box.low - points, points - box.high), 0)
        best = np.minimum(best, np.linalg.norm(outside, axis=1))
    return best

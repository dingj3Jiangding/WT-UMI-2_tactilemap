"""Tactile evidence layer aligned voxel-for-voxel with the rgbd2voxel occupancy grid.

The visual layer is a ``wtumi_recon.occupancy`` evidence grid and is never
modified. Tactile evidence lives in separate arrays on the same grid. The fused
view follows the visual convention: occupied evidence from any source wins,
otherwise free evidence from any source, otherwise unknown.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from wtumi_recon.occupancy import FREE, OCCUPIED, UNKNOWN, EvidenceOccupancyGrid, load_occupancy

RGBD, TACTILE = 1, 2
TACTILE_FORMAT = "wtumi-tactile-evidence-v1"
TACTILE_SEMANTICS = (
    "Tactile evidence on the visual occupancy grid. tactile_hit_count: loaded contact "
    "events on a sensorized link whose contact region touches the cell. tactile_free_count: "
    "cells whose sub-samples were all covered by sensorized link volumes while that link "
    "reported no contact. Absence of contact never clears space outside the link volumes."
)
_UINT32_MAX = np.iinfo(np.uint32).max


@dataclass(frozen=True)
class GridSpec:
    """Cubic grid covering the half-open volume [origin, origin + resolution * voxel_size)."""

    origin_m: tuple[float, float, float]
    voxel_size_m: float
    resolution: int

    def __post_init__(self):
        origin = np.asarray(self.origin_m, dtype=np.float64)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("origin_m must contain three finite values")
        if not np.isfinite(self.voxel_size_m) or self.voxel_size_m <= 0:
            raise ValueError("voxel_size_m must be finite and positive")
        if int(self.resolution) != self.resolution or self.resolution < 1:
            raise ValueError("resolution must be a positive integer")
        object.__setattr__(self, "origin_m", tuple(float(v) for v in origin))
        object.__setattr__(self, "voxel_size_m", float(self.voxel_size_m))
        object.__setattr__(self, "resolution", int(self.resolution))

    @property
    def origin(self) -> np.ndarray:
        return np.asarray(self.origin_m)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.resolution,) * 3

    def index(self, points_world):
        """Return integer xyz indices (..., 3) and an inside mask (...)."""
        points = np.asarray(points_world, dtype=np.float64)
        if points.ndim == 0 or points.shape[-1] != 3:
            raise ValueError("points must have shape (..., 3)")
        grid = (points - self.origin) / self.voxel_size_m
        inside = np.isfinite(grid).all(axis=-1) & (grid >= 0).all(axis=-1) & (grid < self.resolution).all(axis=-1)
        indices = np.floor(np.where(np.isfinite(grid), grid, -1)).astype(np.int64)
        return indices, inside

    def center(self, indices) -> np.ndarray:
        return self.origin + (np.asarray(indices, dtype=np.float64) + 0.5) * self.voxel_size_m

    def matches(self, other: "GridSpec") -> bool:
        return (self.resolution == other.resolution and np.isclose(self.voxel_size_m, other.voxel_size_m, rtol=0, atol=1e-12)
                and np.allclose(self.origin, other.origin, rtol=0, atol=1e-12))

    @classmethod
    def from_scene_config(cls, cfg) -> "GridSpec":
        """Grid that rgbd2voxel builds for a scene: TSDF bounds split into occupancy.resolution cells."""
        rec, occ = cfg["reconstruction"], cfg["occupancy"]
        return cls(tuple(rec["origin_m"]), rec["volume_length_m"] / occ["resolution"], occ["resolution"])


def _saturating_add(array, mask):
    flat = array.reshape(-1)
    target = mask.reshape(-1) & (flat < _UINT32_MAX)
    flat[target] += 1


class TactileVoxelMap:
    """Visual evidence (read-only) plus tactile evidence on one grid."""

    def __init__(self, spec: GridSpec, visual_free=None, visual_hit=None):
        self.spec = spec
        zeros = np.zeros(spec.shape, dtype=np.uint32)
        self.visual_free_count = zeros.copy() if visual_free is None else np.array(visual_free, dtype=np.uint32)
        self.visual_hit_count = zeros.copy() if visual_hit is None else np.array(visual_hit, dtype=np.uint32)
        for name in ("visual_free_count", "visual_hit_count"):
            if getattr(self, name).shape != spec.shape:
                raise ValueError(f"{name} shape does not match the grid")
        self.visual_free_count.setflags(write=False)
        self.visual_hit_count.setflags(write=False)
        self.tactile_free_count = zeros.copy()
        self.tactile_hit_count = zeros.copy()
        # Sub-sample coverage bits used by the sweep integrator (see fusion.py).
        self.sweep_coverage = np.zeros(spec.shape, dtype=np.uint32)
        # Sparse contact records keyed by flat voxel index.
        self.contacts: dict[int, dict] = {}
        self._revision = 0
        self._distance_cache = None

    # ---- construction -------------------------------------------------
    @classmethod
    def empty(cls, origin_m, voxel_size_m, resolution) -> "TactileVoxelMap":
        return cls(GridSpec(tuple(origin_m), voxel_size_m, resolution))

    @classmethod
    def from_grid(cls, grid: EvidenceOccupancyGrid) -> "TactileVoxelMap":
        spec = GridSpec(tuple(grid.origin_m), grid.voxel_size_m, grid.resolution)
        return cls(spec, grid.free_count, grid.hit_count)

    @classmethod
    def from_occupancy(cls, path) -> "TactileVoxelMap":
        data = load_occupancy(path)
        spec = GridSpec(tuple(data["origin_m"]), data["voxel_size_m"], data["resolution"])
        return cls(spec, data["free_count"], data["hit_count"])

    # ---- fused view ---------------------------------------------------
    @property
    def state(self) -> np.ndarray:
        hit = (self.visual_hit_count > 0) | (self.tactile_hit_count > 0)
        free = (self.visual_free_count > 0) | (self.tactile_free_count > 0)
        return np.where(hit, OCCUPIED, np.where(free, FREE, UNKNOWN)).astype(np.uint8)

    @property
    def source(self) -> np.ndarray:
        visual = (self.visual_hit_count > 0) | (self.visual_free_count > 0)
        tactile = (self.tactile_hit_count > 0) | (self.tactile_free_count > 0)
        return (visual * RGBD | tactile * TACTILE).astype(np.uint8)

    def unknown_mask(self):
        return self.state == UNKNOWN

    def free_mask(self):
        return self.state == FREE

    def occupied_mask(self):
        return self.state == OCCUPIED

    def _lookup(self, array, points_world, fill):
        indices, inside = self.spec.index(points_world)
        result = np.full(inside.shape, fill, dtype=np.int16)
        result[inside] = array[tuple(indices[inside].T)]
        return result

    def state_at(self, points_world):
        """Fused state per point; -1 outside the grid (same convention as rgbd2voxel)."""
        return self._lookup(self.state, points_world, -1).astype(np.int8)

    def source_at(self, points_world):
        """Source bitmask per point; -1 outside the grid."""
        return self._lookup(self.source, points_world, -1).astype(np.int8)

    def distance_to_occupied(self, points_world):
        """Distance in metres from each point's cell centre to the nearest occupied cell centre.

        NaN outside the grid; inf when no cell is occupied.
        """
        if self._distance_cache is None or self._distance_cache[0] != self._revision:
            occupied = self.occupied_mask()
            if occupied.any():
                distance = ndimage.distance_transform_edt(~occupied) * self.spec.voxel_size_m
            else:
                distance = np.full(self.spec.shape, np.inf)
            self._distance_cache = (self._revision, distance)
        indices, inside = self.spec.index(points_world)
        result = np.full(inside.shape, np.nan)
        result[inside] = self._distance_cache[1][tuple(indices[inside].T)]
        return result

    def local_crop(self, center_world, half_extent_cells: int):
        """Fused state and source in a cube of (2h+1)^3 cells around a point; outside cells are unknown/0."""
        h = int(half_extent_cells)
        if h < 0:
            raise ValueError("half_extent_cells must be nonnegative")
        center, _ = self.spec.index(np.asarray(center_world, dtype=np.float64))
        size = 2 * h + 1
        state = np.full((size,) * 3, UNKNOWN, dtype=np.uint8)
        source = np.zeros((size,) * 3, dtype=np.uint8)
        low = center - h
        src_lo = np.maximum(low, 0)
        src_hi = np.minimum(low + size, self.spec.resolution)
        if (src_hi > src_lo).all():
            dst_lo = src_lo - low
            dst_hi = dst_lo + (src_hi - src_lo)
            src = tuple(slice(a, b) for a, b in zip(src_lo, src_hi))
            dst = tuple(slice(a, b) for a, b in zip(dst_lo, dst_hi))
            state[dst] = self.state[src]
            source[dst] = self.source[src]
        return state, source

    # ---- bookkeeping ---------------------------------------------------
    def _touched(self):
        self._revision += 1

    def summary(self) -> dict:
        state, source = self.state, self.source
        visual_state = np.where(self.visual_hit_count > 0, OCCUPIED,
                                np.where(self.visual_free_count > 0, FREE, UNKNOWN))
        names = {UNKNOWN: "unknown", FREE: "free", OCCUPIED: "occupied"}
        result = {"total_cells": int(state.size)}
        for code, name in names.items():
            result[f"{name}_cells"] = int(np.count_nonzero(state == code))
            for src_name, bit in (("rgbd", RGBD), ("tactile", TACTILE)):
                result[f"{name}_{src_name}_cells"] = int(np.count_nonzero((state == code) & (source & bit > 0)))
        result["visual_unknown_cells"] = int(np.count_nonzero(visual_state == UNKNOWN))
        result["unknown_resolved_by_tactile"] = int(np.count_nonzero((visual_state == UNKNOWN) & (state != UNKNOWN)))
        result["tactile_vs_visual_conflict_cells"] = int(np.count_nonzero(
            ((self.tactile_hit_count > 0) & (self.visual_free_count > 0) & (self.visual_hit_count == 0))
            | ((self.tactile_free_count > 0) & (self.visual_hit_count > 0))))
        result["contact_cells"] = len(self.contacts)
        result.update(origin_m=list(self.spec.origin_m), voxel_size_m=self.spec.voxel_size_m,
                      resolution=self.spec.resolution)
        return result

    # ---- persistence ---------------------------------------------------
    def save_tactile(self, path):
        """Save only the tactile layer; the visual occupancy file stays untouched."""
        keys = np.array(sorted(self.contacts), dtype=np.int64)
        records = [self.contacts[k] for k in keys]
        np.savez_compressed(
            Path(path), format=TACTILE_FORMAT, semantics=TACTILE_SEMANTICS,
            origin_m=self.spec.origin, voxel_size_m=self.spec.voxel_size_m, resolution=self.spec.resolution,
            axis_order="xyz", flat_order="C",
            tactile_free_count=self.tactile_free_count, tactile_hit_count=self.tactile_hit_count,
            sweep_coverage=self.sweep_coverage,
            contact_flat_index=keys,
            contact_count=np.array([r["count"] for r in records], dtype=np.uint32),
            contact_max_force_n=np.array([r["max_force_n"] for r in records], dtype=np.float64),
            contact_last_t_s=np.array([r["last_t_s"] for r in records], dtype=np.float64),
            contact_link=np.array([r["link"] for r in records], dtype=np.str_),
            contact_normal_w=np.array([r["normal_w"] for r in records], dtype=np.float64).reshape(-1, 3),
        )

    def load_tactile(self, path):
        """Load a tactile layer saved for exactly this grid."""
        with np.load(Path(path), allow_pickle=False) as data:
            for key, value in {"format": TACTILE_FORMAT, "axis_order": "xyz", "flat_order": "C"}.items():
                if key not in data or data[key].item() != value:
                    raise ValueError(f"unsupported tactile layer {key}")
            spec = GridSpec(tuple(data["origin_m"]), data["voxel_size_m"].item(), data["resolution"].item())
            if not spec.matches(self.spec):
                raise ValueError("tactile layer grid does not match the visual grid")
            arrays = {k: data[k].copy() for k in ("tactile_free_count", "tactile_hit_count", "sweep_coverage")}
            for key, array in arrays.items():
                if array.shape != self.spec.shape or array.dtype != np.uint32:
                    raise ValueError(f"invalid tactile array {key}")
            contacts = {
                int(k): {"count": int(c), "max_force_n": float(f), "last_t_s": float(t), "link": str(link),
                         "normal_w": [float(v) for v in n]}
                for k, c, f, t, link, n in zip(data["contact_flat_index"], data["contact_count"],
                                               data["contact_max_force_n"], data["contact_last_t_s"],
                                               data["contact_link"], data["contact_normal_w"])
            }
        self.tactile_free_count, self.tactile_hit_count = arrays["tactile_free_count"], arrays["tactile_hit_count"]
        self.sweep_coverage = arrays["sweep_coverage"]
        self.contacts = contacts
        self._touched()
        return self

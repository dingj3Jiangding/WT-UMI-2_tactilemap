"""Write link-level tactile observations into a TactileVoxelMap.

Two kinds of evidence:

* ``integrate_contact``: a loaded contact on a sensorized link marks the cells
  touched by a sphere of radius ``sigma_m`` around the contact point occupied.
  The contact is unexpected when the map believed the material behind the
  contact surface was empty: the cells half a voxel and one voxel inside the
  surface (against the surface normal) were both free and not occupied. Contact
  points lie on surfaces, and the air cell in front of a surface is legitimately
  free, so the contact's own cell is not used. Without a normal, the contact's
  own cell is checked. Deciding to cancel an action is left to the caller.
* ``integrate_sweep``: while a sensorized link reports no contact, the volume
  of its collision capsule is empty. Each cell carries a 3x3x3 lattice of
  sample points (corners, edge/face centres and centre). A cell becomes
  tactile-free once every sample has been inside some non-contacting capsule.
  Because a capsule is convex, a cell covered by one capsule at one instant is
  exactly inside it; coverage accumulated over several instants is a sampled
  approximation of the swept volume.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from wtumi_recon.occupancy import FREE, OCCUPIED

from .voxel_map import TactileVoxelMap, _saturating_add

_FRACTIONS = np.array([0.0, 0.5, 1.0])
_LATTICE = np.stack(np.meshgrid(_FRACTIONS, _FRACTIONS, _FRACTIONS, indexing="ij"), axis=-1).reshape(-1, 3)
_BITS = (np.uint32(1) << np.arange(len(_LATTICE), dtype=np.uint32)).astype(np.uint32)
FULL_COVERAGE = np.uint32((1 << len(_LATTICE)) - 1)


@dataclass(frozen=True)
class ContactEvent:
    """A loaded contact on one sensorized link, in world coordinates."""

    t_s: float
    link: str
    pos_w: np.ndarray
    normal_w: np.ndarray
    force_n: float
    sigma_m: float = 0.01


@dataclass(frozen=True)
class Capsule:
    """Segment p0-p1 swept by a sphere of ``radius_m``, in world coordinates."""

    p0_w: np.ndarray
    p1_w: np.ndarray
    radius_m: float


@dataclass(frozen=True)
class LinkSweep:
    """Pose of one sensorized link's collision capsule at one instant."""

    t_s: float
    link: str
    capsule: Capsule
    contacted: bool


@dataclass
class ContactResult:
    event: ContactEvent
    cells: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.int64))
    new_cells: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.int64))
    inside_grid: bool = False
    unexpected: bool = False


def _candidate_cells(spec, low_w, high_w):
    lo = np.floor((np.asarray(low_w) - spec.origin) / spec.voxel_size_m).astype(np.int64)
    hi = np.floor((np.asarray(high_w) - spec.origin) / spec.voxel_size_m).astype(np.int64)
    lo, hi = np.maximum(lo, 0), np.minimum(hi, spec.resolution - 1)
    if (hi < lo).any():
        return np.empty((0, 3), dtype=np.int64)
    axes = [np.arange(a, b + 1) for a, b in zip(lo, hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _believed_empty(tmap: TactileVoxelMap, pos, normal) -> bool:
    """Did the map (before this contact) call the touched material's location free?"""
    norm = np.linalg.norm(normal)
    if np.isfinite(norm) and norm > 1e-9:
        inward = -normal / norm * tmap.spec.voxel_size_m
        points = np.stack([pos + 0.5 * inward, pos + inward])
    else:
        points = pos[None]
    states = tmap.state_at(points)
    return bool((states == FREE).all())


def integrate_contact(tmap: TactileVoxelMap, event: ContactEvent) -> ContactResult:
    spec = tmap.spec
    pos = np.asarray(event.pos_w, dtype=np.float64)
    if pos.shape != (3,) or not np.isfinite(pos).all():
        raise ValueError("contact pos_w must contain three finite values")
    if event.sigma_m < 0:
        raise ValueError("contact sigma_m must be nonnegative")
    result = ContactResult(event)
    own, inside = spec.index(pos)
    candidates = _candidate_cells(spec, pos - event.sigma_m, pos + event.sigma_m)
    if len(candidates):
        lower = spec.origin + candidates * spec.voxel_size_m
        nearest = np.clip(pos, lower, lower + spec.voxel_size_m)
        candidates = candidates[np.linalg.norm(nearest - pos, axis=1) <= event.sigma_m]
    if not len(candidates):
        return result
    result.cells, result.inside_grid = candidates, bool(inside)
    result.unexpected = _believed_empty(tmap, pos, np.asarray(event.normal_w, dtype=np.float64))
    result.new_cells = candidates[tmap.tactile_hit_count[tuple(candidates.T)] == 0]
    mask = np.zeros(spec.shape, dtype=bool)
    mask[tuple(candidates.T)] = True
    _saturating_add(tmap.tactile_hit_count, mask)
    normal = np.asarray(event.normal_w, dtype=np.float64)
    for flat in np.ravel_multi_index(candidates.T, spec.shape):
        record = tmap.contacts.setdefault(int(flat), {"count": 0, "max_force_n": 0.0, "last_t_s": -np.inf,
                                                      "link": event.link, "normal_w": [0.0, 0.0, 0.0]})
        record["count"] += 1
        if event.force_n >= record["max_force_n"]:
            record["max_force_n"] = float(event.force_n)
            record["normal_w"] = [float(v) for v in normal]
            record["link"] = event.link
        record["last_t_s"] = max(record["last_t_s"], float(event.t_s))
    tmap._touched()
    return result


def _segment_distance(points, p0, p1):
    direction = p1 - p0
    length2 = float(direction @ direction)
    if length2 == 0:
        return np.linalg.norm(points - p0, axis=-1)
    t = np.clip(((points - p0) @ direction) / length2, 0.0, 1.0)
    return np.linalg.norm(points - (p0 + t[..., None] * direction), axis=-1)


_NO_CELLS = np.empty((0, 3), dtype=np.int64)


def integrate_sweep(tmap: TactileVoxelMap, sweep: LinkSweep) -> np.ndarray:
    """Accumulate free-space coverage for a non-contacting link; return the cells that just became free (N, 3)."""
    if sweep.contacted:
        return _NO_CELLS
    spec = tmap.spec
    p0 = np.asarray(sweep.capsule.p0_w, dtype=np.float64)
    p1 = np.asarray(sweep.capsule.p1_w, dtype=np.float64)
    radius = float(sweep.capsule.radius_m)
    if radius <= 0 or not (np.isfinite(p0).all() and np.isfinite(p1).all()):
        raise ValueError("capsule must have finite endpoints and positive radius")
    candidates = _candidate_cells(spec, np.minimum(p0, p1) - radius, np.maximum(p0, p1) + radius)
    if not len(candidates):
        return _NO_CELLS
    samples = spec.origin + (candidates[:, None, :] + _LATTICE[None]) * spec.voxel_size_m
    covered = _segment_distance(samples, p0, p1) <= radius
    bits = np.bitwise_or.reduce(np.where(covered, _BITS, np.uint32(0)), axis=1).astype(np.uint32)
    touched = bits > 0
    if not touched.any():
        return _NO_CELLS
    candidates, bits = candidates[touched], bits[touched]
    index = tuple(candidates.T)
    before = tmap.sweep_coverage[index]
    after = before | bits
    tmap.sweep_coverage[index] = after
    newly = (after == FULL_COVERAGE) & (before != FULL_COVERAGE)
    if newly.any():
        mask = np.zeros(spec.shape, dtype=bool)
        mask[tuple(candidates[newly].T)] = True
        _saturating_add(tmap.tactile_free_count, mask)
        tmap._touched()
    return candidates[newly]


__all__ = ["ContactEvent", "Capsule", "LinkSweep", "ContactResult", "integrate_contact", "integrate_sweep",
           "FULL_COVERAGE", "OCCUPIED", "FREE"]

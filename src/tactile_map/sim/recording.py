"""Per-step recording of a probing run, for offline video rendering and viewer replay.

``trajectory.npz`` holds, for every control step: time, full ``qpos``, phase,
probe index, the net force on each sensorized link, the contacts of that step
and the map cells that changed. Replaying it needs only plain MuJoCo, so a run
can be simulated on one machine (e.g. a cluster GPU node) and watched on another.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..map.voxel_map import GridSpec
from .probe_script import PHASES
from .robot import SENSED_GEOMS

TRAJECTORY_FORMAT = "tactile-map-trajectory-v1"


class RunRecorder:
    def __init__(self, grid: GridSpec, target_names):
        self.grid = grid
        self.target_names = list(target_names)
        self.target_index = -1
        self.t, self.qpos, self.phase, self.target, self.link_force, self.unsensed = [], [], [], [], [], []
        self.change_step, self.change_flat, self.change_kind = [], [], []
        self.contact_step, self.contact_link, self.contact_pos, self.contact_normal = [], [], [], []
        self.contact_force, self.contact_unexpected = [], []

    def on_step(self, rig, obs, phase, changes):
        step = len(self.t)
        self.t.append(obs.t_s)
        self.qpos.append(rig.qpos())
        self.phase.append(PHASES.index(phase))
        self.target.append(self.target_index)
        self.link_force.append([obs.link_force_n[g] for g in SENSED_GEOMS])
        self.unsensed.append(len(obs.unsensed))
        for kind, cells in ((0, changes.new_free), (1, changes.new_occupied)):
            if len(cells):
                flat = np.ravel_multi_index(np.asarray(cells).T, self.grid.shape)
                self.change_step.extend([step] * len(flat))
                self.change_flat.extend(flat.tolist())
                self.change_kind.extend([kind] * len(flat))
        for event in obs.contacts:
            self.contact_step.append(step)
            self.contact_link.append(SENSED_GEOMS.index(event.link))
            self.contact_pos.append(event.pos_w)
            self.contact_normal.append(event.normal_w)
            self.contact_force.append(event.force_n)
        if obs.contacts:
            self.contact_unexpected.extend([changes.unexpected] * len(obs.contacts))

    def save(self, path):
        np.savez_compressed(
            Path(path), format=TRAJECTORY_FORMAT,
            t_s=np.array(self.t), qpos=np.array(self.qpos), phase=np.array(self.phase, dtype=np.int8),
            target=np.array(self.target, dtype=np.int16), link_force_n=np.array(self.link_force).reshape(-1, len(SENSED_GEOMS)),
            unsensed_contacts=np.array(self.unsensed, dtype=np.int16),
            phase_names=np.array(PHASES), target_names=np.array(self.target_names), link_names=np.array(SENSED_GEOMS),
            grid_origin_m=self.grid.origin, grid_voxel_size_m=self.grid.voxel_size_m, grid_resolution=self.grid.resolution,
            change_step=np.array(self.change_step, dtype=np.int64), change_flat=np.array(self.change_flat, dtype=np.int64),
            change_kind=np.array(self.change_kind, dtype=np.int8),
            contact_step=np.array(self.contact_step, dtype=np.int64), contact_link=np.array(self.contact_link, dtype=np.int8),
            contact_pos_w=np.array(self.contact_pos).reshape(-1, 3), contact_normal_w=np.array(self.contact_normal).reshape(-1, 3),
            contact_force_n=np.array(self.contact_force), contact_unexpected=np.array(self.contact_unexpected, dtype=bool),
        )


class Trajectory:
    """Loaded ``trajectory.npz`` with time lookups used by the renderer and the viewer."""

    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as data:
            if data["format"].item() != TRAJECTORY_FORMAT:
                raise ValueError("unsupported trajectory file")
            self.data = {k: data[k] for k in data.files}
        d = self.data
        self.t = d["t_s"]
        self.grid = GridSpec(tuple(d["grid_origin_m"]), d["grid_voxel_size_m"].item(), d["grid_resolution"].item())
        self.phase_names = [str(p) for p in d["phase_names"]]
        self.target_names = [str(n) for n in d["target_names"]]
        self.link_names = [str(n) for n in d["link_names"]]

    @property
    def duration_s(self) -> float:
        return float(self.t[-1]) if len(self.t) else 0.0

    def step_at(self, t: float) -> int:
        """Index of the last recorded step at or before time ``t`` (0 before the first step)."""
        return int(max(np.searchsorted(self.t, t, side="right") - 1, 0))

    def qpos_at(self, t: float) -> np.ndarray:
        """Linear interpolation between recorded steps (all robot joints are hinges; the base is fixed)."""
        q = self.data["qpos"]
        if t <= self.t[0]:
            return q[0]
        if t >= self.t[-1]:
            return q[-1]
        i = int(np.searchsorted(self.t, t) - 1)
        a = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        return (1 - a) * q[i] + a * q[i + 1]

    def cells_until(self, step: int):
        """Flat indices and kinds (0 free, 1 occupied) of every cell changed at or before ``step``."""
        n = int(np.searchsorted(self.data["change_step"], step, side="right"))
        return self.data["change_flat"][:n], self.data["change_kind"][:n]

    def contacts_at(self, step: int):
        mask = self.data["contact_step"] == step
        return (self.data["contact_pos_w"][mask], self.data["contact_normal_w"][mask],
                self.data["contact_force_n"][mask])

"""Watch a run in the native MuJoCo viewer, live during simulation or replayed from ``trajectory.npz``.

Needs a display (GLFW). Do not set ``MUJOCO_GL=egl`` for the viewer.

Replay keys: Space pause/resume, Right/Left jump 1 s, Up/Down double/halve speed,
Backspace restart, M show/hide the map cells.
"""

from __future__ import annotations

import time

import mujoco
import mujoco.viewer
import numpy as np

from ..sim.recording import Trajectory
from .render import VIEWS, add_overlay, make_see_through, map_cells, visible_cells

_KEY_SPACE, _KEY_RIGHT, _KEY_LEFT, _KEY_DOWN, _KEY_UP, _KEY_BACKSPACE, _KEY_M = 32, 262, 263, 264, 265, 259, 77


def _set_camera(cam, view="oblique"):
    eye, target = (np.asarray(v, dtype=float) for v in VIEWS[view])
    offset = eye - target
    cam.lookat[:] = target
    cam.distance = float(np.linalg.norm(offset))
    cam.azimuth = float(np.degrees(np.arctan2(offset[1], offset[0])) + 180)
    cam.elevation = float(-np.degrees(np.arcsin(offset[2] / np.linalg.norm(offset))))


def _status(viewer, lines: str):
    if hasattr(viewer, "set_texts"):
        viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, lines, ""))


def replay(model: mujoco.MjModel, trajectory: Trajectory, speed: float = 1.0, loop: bool = True):
    make_see_through(model)
    data = mujoco.MjData(model)
    state = {"t": 0.0, "speed": speed, "paused": False, "map": True}

    def on_key(key):
        if key == _KEY_SPACE:
            state["paused"] = not state["paused"]
        elif key == _KEY_RIGHT:
            state["t"] = min(state["t"] + 1.0, trajectory.duration_s)
        elif key == _KEY_LEFT:
            state["t"] = max(state["t"] - 1.0, 0.0)
        elif key == _KEY_UP:
            state["speed"] = min(state["speed"] * 2, 16.0)
        elif key == _KEY_DOWN:
            state["speed"] = max(state["speed"] / 2, 1 / 16)
        elif key == _KEY_BACKSPACE:
            state["t"] = 0.0
        elif key == _KEY_M:
            state["map"] = not state["map"]

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        _set_camera(viewer.cam)
        last = time.perf_counter()
        while viewer.is_running():
            now = time.perf_counter()
            if not state["paused"]:
                state["t"] += (now - last) * state["speed"]
            last = now
            if state["t"] > trajectory.duration_s:
                state["t"] = 0.0 if loop else trajectory.duration_s
            step = trajectory.step_at(state["t"])
            data.qpos[:] = trajectory.qpos_at(state["t"])
            mujoco.mj_forward(model, data)
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                if state["map"]:
                    free, occupied = visible_cells(trajectory.grid, *trajectory.cells_until(step))
                    add_overlay(viewer.user_scn, trajectory.grid.voxel_size_m, free, occupied,
                                trajectory.contacts_at(step))
            d = trajectory.data
            target = int(d["target"][step])
            name = trajectory.target_names[target] if target >= 0 else "settling"
            phase = trajectory.phase_names[int(d["phase"][step])]
            _status(viewer, f"t = {state['t']:.2f} s   x{state['speed']:g}{'  PAUSED' if state['paused'] else ''}\n"
                            f"{name}  [{phase}]\nmax link force {d['link_force_n'][step].max():.1f} N")
            viewer.sync()
            time.sleep(1 / 60)


class LiveViewer:
    """Per-step callback that mirrors the GPU rig into a viewer window at ``speed`` x real time."""

    def __init__(self, rig, tmap, speed: float = 1.0, max_hz: float = 60.0):
        self.rig, self.tmap, self.speed, self.period = rig, tmap, speed, 1.0 / max_hz
        self.model = rig.sim.mj_model
        make_see_through(self.model)
        self.data = mujoco.MjData(self.model)
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        _set_camera(self.viewer.cam)
        self._wall0 = time.perf_counter()
        self._last_draw = -np.inf
        self._sim0 = rig.t_s
        # Cells accumulated from per-step changes (occupied cells are drawn over free ones).
        free, occupied = map_cells(tmap)
        self._free, self._occupied = list(free), list(occupied)

    def on_step(self, rig, obs, phase, changes):
        if not self.viewer.is_running():
            return
        spec = self.tmap.spec
        self._free.extend(spec.center(changes.new_free))
        self._occupied.extend(spec.center(changes.new_occupied))
        now = time.perf_counter()
        if now - self._last_draw >= self.period:
            self._last_draw = now
            self.data.qpos[:] = rig.qpos()
            mujoco.mj_forward(self.model, self.data)
            contacts = (np.array([c.pos_w for c in obs.contacts]).reshape(-1, 3),
                        np.array([c.normal_w for c in obs.contacts]).reshape(-1, 3),
                        np.array([c.force_n for c in obs.contacts]))
            with self.viewer.lock():
                self.viewer.user_scn.ngeom = 0
                add_overlay(self.viewer.user_scn, spec.voxel_size_m, self._free, self._occupied, contacts)
            _status(self.viewer, f"t = {rig.t_s:.2f} s  [{phase}]  x{self.speed:g}\n"
                                 f"max link force {max(obs.link_force_n.values()):.1f} N")
            self.viewer.sync()
        ahead = (rig.t_s - self._sim0) / self.speed - (time.perf_counter() - self._wall0)
        if ahead > 0:
            time.sleep(ahead)

    def close(self):
        self.viewer.close()

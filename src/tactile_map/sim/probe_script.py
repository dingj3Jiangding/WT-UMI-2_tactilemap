"""Scripted probing used to exercise the tactile map. Not a probing policy.

Each probe has two Cartesian segments for the hand capsule centre:

1. ``move``: from the current hand position to a pre-contact point ``pre_w``
   (minimum-jerk timing), through space expected to be free;
2. ``probe``: a straight line from ``pre_w`` towards ``goal_w`` (placed beyond
   the expected surface) at constant ``probe_speed_mps``, then ``hold``.

Joint targets come from damped least-squares IK solved waypoint by waypoint,
warm-started from the previous waypoint and pulled towards the kneeling pose in
the null space. IK ignores collisions. During ``move``, ``probe`` and ``hold``
the motion stops when a sensorized link exceeds ``stop_force_n`` or when the map
flags a contact as unexpected. The arm then retraces its commanded path back to
the kneeling pose (``retreat``) and settles.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from ..map.fusion import integrate_contact, integrate_sweep
from ..map.voxel_map import TactileVoxelMap
from .rig import StepObservation, TactileRig
from .robot import arm_joint_names

PHASES = ("settle", "move", "probe", "hold", "retreat")
_EMPTY = np.empty((0, 3), dtype=np.int64)


@dataclass(frozen=True)
class ProbeTarget:
    name: str
    side: str
    pre_w: tuple[float, float, float]
    goal_w: tuple[float, float, float]
    probe_speed_mps: float = 0.08
    move_s: float = 1.5


@dataclass
class ReachLog:
    target: str
    stop_reason: str = "completed"
    stop_phase: str | None = None
    stop_t_s: float | None = None
    first_contact_t_s: float | None = None
    max_force_n: float = 0.0
    contacts: int = 0
    unexpected: int = 0
    unsensed: int = 0
    newly_free_cells: int = 0
    newly_occupied_cells: int = 0
    ik_error_m: float = 0.0
    final_hand_error_m: float = 0.0


@dataclass
class ProbeRecord:
    """Everything a run produces besides the map."""

    reaches: list[ReachLog] = field(default_factory=list)
    contact_rows: list[tuple] = field(default_factory=list)   # t, link, pos(3), normal(3), force, unexpected
    unsensed_rows: list[tuple] = field(default_factory=list)  # t, geom, force


@dataclass
class StepChanges:
    """Map changes caused by one control step."""

    new_occupied: np.ndarray = field(default_factory=lambda: _EMPTY)
    new_free: np.ndarray = field(default_factory=lambda: _EMPTY)
    unexpected: bool = False


class _ArmIK:
    """Damped least-squares IK for one arm's hand capsule centre on a CPU copy of the model."""

    def __init__(self, rig: TactileRig, side: str, damping: float = 0.05, max_step_rad: float = 0.1,
                 posture_gain: float = 0.05):
        self.model = rig.sim.mj_model
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = rig.qpos()
        self.names = arm_joint_names(side)
        joint_ids = [self.model.joint(f"robot/{n}").id for n in self.names]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in joint_ids])
        self.dadr = np.array([self.model.jnt_dofadr[j] for j in joint_ids])
        self.limits = self.model.jnt_range[joint_ids]
        self.geom = self.model.geom(f"robot/{side}_hand_collision").id
        self.rest = rig.home_joint_pos(self.names)
        self.damping, self.max_step, self.posture_gain = damping, max_step_rad, posture_gain
        self._jac = np.zeros((3, self.model.nv))

    def hand(self, q) -> np.ndarray:
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.geom_xpos[self.geom].copy()

    def solve(self, goal, q0, iterations: int = 40):
        goal = np.asarray(goal, dtype=np.float64)
        self.data.qpos[self.qadr] = q0
        eye = np.eye(len(self.qadr))
        for _ in range(iterations):
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            error = goal - self.data.geom_xpos[self.geom]
            if np.linalg.norm(error) < 1e-4:
                break
            mujoco.mj_jacGeom(self.model, self.data, self._jac, None, self.geom)
            j = self._jac[:, self.dadr]
            pinv = j.T @ np.linalg.inv(j @ j.T + self.damping**2 * np.eye(3))
            q = self.data.qpos[self.qadr]
            step = pinv @ error + (eye - pinv @ j) @ (self.posture_gain * (self.rest - q))
            step *= min(1.0, self.max_step / max(np.abs(step).max(), 1e-12))
            self.data.qpos[self.qadr] = np.clip(q + step, self.limits[:, 0], self.limits[:, 1])
        q = self.data.qpos[self.qadr].copy()
        return q, float(np.linalg.norm(goal - self.hand(q)))

    def path(self, points, q0, iterations: int = 40):
        joints, q = [], np.asarray(q0, dtype=np.float64)
        error = 0.0
        for point in points:
            q, error = self.solve(point, q, iterations)
            joints.append(q)
        return np.array(joints).reshape(-1, len(self.qadr)), error


def _min_jerk(n):
    s = np.arange(1, n + 1) / n
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def record_observation(tmap: TactileVoxelMap, obs: StepObservation, log: ReachLog, record: ProbeRecord) -> StepChanges:
    changes = StepChanges()
    occupied = []
    for event in obs.contacts:
        result = integrate_contact(tmap, event)
        changes.unexpected |= result.unexpected
        occupied.append(result.new_cells)
        log.contacts += 1
        log.unexpected += int(result.unexpected)
        log.max_force_n = max(log.max_force_n, event.force_n)
        if log.first_contact_t_s is None:
            log.first_contact_t_s = event.t_s
        record.contact_rows.append((event.t_s, event.link, *event.pos_w, *event.normal_w, event.force_n,
                                    result.unexpected))
    free = [integrate_sweep(tmap, sweep) for sweep in obs.sweeps]
    for violation in obs.unsensed:
        log.unsensed += 1
        record.unsensed_rows.append((violation.t_s, violation.geom, violation.force_n))
    if occupied:
        changes.new_occupied = np.unique(np.concatenate(occupied), axis=0)
    if any(len(f) for f in free):
        changes.new_free = np.unique(np.concatenate(free), axis=0)
    log.newly_occupied_cells += len(changes.new_occupied)
    log.newly_free_cells += len(changes.new_free)
    return changes


def settle(rig: TactileRig, tmap: TactileVoxelMap, record: ProbeRecord, seconds: float, log: ReachLog,
           on_step=None):
    control_dt = rig.sim.mj_model.opt.timestep * rig.control_substeps
    for _ in range(int(round(seconds / control_dt))):
        obs = rig.step()
        changes = record_observation(tmap, obs, log, record)
        if on_step is not None:
            on_step(rig, obs, "settle", changes)


def run_probe(rig: TactileRig, tmap: TactileVoxelMap, target: ProbeTarget, record: ProbeRecord,
              stop_force_n: float = 20.0, cancel_on_unexpected: bool = True, hold_s: float = 0.8,
              retreat_speedup: int = 2, settle_s: float = 0.3, on_step=None, on_turnaround=None) -> ReachLog:
    """Execute one probe. ``on_step(rig, obs, phase, changes)`` is called after every control step and
    ``on_turnaround(rig, log)`` once at the deepest point, before the retreat."""
    log = ReachLog(target.name)
    control_dt = rig.sim.mj_model.opt.timestep * rig.control_substeps
    ik = _ArmIK(rig, target.side)
    names = ik.names
    q_start = rig.current_joint_pos(names)
    hand0 = ik.hand(q_start)
    pre, goal = np.asarray(target.pre_w, float), np.asarray(target.goal_w, float)
    n_move = max(1, int(round(target.move_s / control_dt)))
    move_points = hand0 + (pre - hand0) * _min_jerk(n_move)[:, None]
    n_probe = max(1, int(round(np.linalg.norm(goal - pre) / target.probe_speed_mps / control_dt)))
    probe_points = pre + (goal - pre) * (np.arange(1, n_probe + 1) / n_probe)[:, None]
    q_move, _ = ik.path(move_points, q_start)
    q_probe, log.ik_error_m = ik.path(probe_points, q_move[-1])
    plan = ([("move", q) for q in q_move] + [("probe", q) for q in q_probe]
            + [("hold", q_probe[-1])] * int(round(hold_s / control_dt)))

    executed = [q_start]
    for phase, q in plan:
        rig.set_targets(names, q)
        obs = rig.step()
        changes = record_observation(tmap, obs, log, record)
        if on_step is not None:
            on_step(rig, obs, phase, changes)
        if phase != "hold":
            executed.append(q)
        if max(obs.link_force_n.values()) > stop_force_n:
            log.stop_reason, log.stop_phase, log.stop_t_s = "force_limit", phase, obs.t_s
            break
        if changes.unexpected and cancel_on_unexpected:
            log.stop_reason, log.stop_phase, log.stop_t_s = "unexpected_contact", phase, obs.t_s
            break
    log.final_hand_error_m = rig.hand_distance(target.side, target.goal_w)
    if on_turnaround is not None:
        on_turnaround(rig, log)
    for q in executed[::-1][::retreat_speedup] + [q_start]:
        rig.set_targets(names, q)
        obs = rig.step()
        changes = record_observation(tmap, obs, log, record)
        if on_step is not None:
            on_step(rig, obs, "retreat", changes)
    settle(rig, tmap, record, settle_s, log, on_step)
    return log


DEFAULT_TARGETS = (
    # Straight up into the low ceiling's underside (z = 0.85, starts at y = 0.45).
    ProbeTarget("left_up_to_low_ceiling", "left", pre_w=(-0.2, 0.55, 0.62), goal_w=(-0.2, 0.55, 0.92)),
    # Sideways into the left wall's inner face (x = -0.57).
    ProbeTarget("left_out_to_wall", "left", pre_w=(-0.32, 0.3, 0.6), goal_w=(-0.62, 0.3, 0.6)),
    # Straight down onto the block's top face (z = 0.35).
    ProbeTarget("right_down_to_block", "right", pre_w=(0.25, 0.5, 0.58), goal_w=(0.25, 0.5, 0.3)),
    # Forward and up into open space ahead on the right: no contact expected.
    ProbeTarget("right_forward_free", "right", pre_w=(0.25, 0.2, 0.5), goal_w=(0.33, 0.38, 0.68)),
    # Straight ahead at chest height through space the head camera saw as free. In low_tunnel it is
    # empty; low_tunnel_glass hides a glass panel at y = 0.72 m here (an "unexpected contact" test).
    ProbeTarget("right_forward_high", "right", pre_w=(0.15, 0.48, 0.62), goal_w=(0.15, 0.78, 0.62)),
)

"""Fixed-base Unitree G1 (mjlab asset) in a kneeling, forward-leaning pose.

The floating base is removed so balance cannot interfere with tactile checks;
the pelvis is welded at a pose chosen so the knees rest on the floor. Body
gravity compensation is on by default so scripted arm targets are tracked.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg, get_spec
from mjlab.entity import EntityCfg
from mjlab.utils.string import resolve_expr

SIDES = ("left", "right")
ARM_LINKS = {"upper_arm": "shoulder_yaw_collision", "forearm": "elbow_yaw_collision",
             "wrist": "wrist_collision", "hand": "hand_collision"}
# Collision capsules carrying skin in the tactile_arm branch (env_cfgs.py G1_ARM_CAPSULES).
SENSED_GEOMS = tuple(f"{side}_{geom}" for side in SIDES for geom in ARM_LINKS.values())
# Upper-body collision geoms without skin: touching the environment with them is a violation.
UNSENSED_GEOMS = ("pelvis_collision", "torso_collision", "head_collision")
# Legs rest on the floor while kneeling; their contacts are expected support.
SUPPORT_GEOM_PATTERN = r"^(left|right)_(hip|thigh|shin|linkage_brace|foot[1-7])_collision$"
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")


def _quat_from_yaw_pitch(yaw_deg, pitch_deg):
    """World yaw about +Z, then body pitch about the rotated +Y (positive leans forward)."""
    yaw = np.zeros(4)
    mujoco.mju_axisAngle2Quat(yaw, [0, 0, 1], np.radians(yaw_deg))
    pitch = np.zeros(4)
    mujoco.mju_axisAngle2Quat(pitch, [0, 1, 0], np.radians(pitch_deg))
    result = np.zeros(4)
    mujoco.mju_mulQuat(result, yaw, pitch)
    return result


@dataclass
class KneelPose:
    """Base placement and joint angles. G1 faces +X, so yaw 90 degrees faces the tunnel's +Y."""

    xy_m: tuple[float, float] = (0.0, 0.0)
    yaw_deg: float = 90.0
    lean_deg: float = 30.0
    floor_z_m: float = 0.0
    clearance_m: float = 0.003
    gravity_compensation: bool = True
    joint_pos: dict[str, float] = field(default_factory=lambda: {
        ".*_hip_pitch_joint": -0.52,   # thighs stay vertical while the pelvis leans 30 degrees
        ".*_knee_joint": 1.57,         # shins back along the floor
        ".*_ankle_pitch_joint": 0.3,
        ".*_elbow_joint": 1.2,
        ".*_shoulder_pitch_joint": 0.3,
        "left_shoulder_roll_joint": 0.25,
        "right_shoulder_roll_joint": -0.25,
        "waist_pitch_joint": 0.3,
    })


def _resolved_joint_values(model, patterns):
    """Same rule as mjlab's init_state: first matching pattern wins, unmatched joints get 0."""
    names = tuple(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt))
    return dict(zip(names, resolve_expr(patterns, names, 0.0)))


def _fixed_spec(pose: KneelPose, height_m: float) -> mujoco.MjSpec:
    spec = get_spec()
    spec.delete(spec.joint("floating_base_joint"))
    pelvis = spec.body("pelvis")
    pelvis.pos = [pose.xy_m[0], pose.xy_m[1], height_m]
    pelvis.quat = _quat_from_yaw_pitch(pose.yaw_deg, pose.lean_deg)
    for key in list(spec.keys):
        spec.delete(key)
    if pose.gravity_compensation:
        # Stands in for a gravity feed-forward term in the arm controller, so the
        # PD position actuators track scripted targets instead of sagging.
        for body in spec.bodies[1:]:
            body.gravcomp = 1.0
    return spec


def kneel_height(pose: KneelPose) -> float:
    """Pelvis height that puts the lowest leg collision geom just above the floor."""
    model = _fixed_spec(pose, 0.0).compile()
    data = mujoco.MjData(model)
    for name, value in _resolved_joint_values(model, pose.joint_pos).items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    mujoco.mj_kinematics(model, data)
    lowest = np.inf
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if not name.endswith("_collision"):
            continue
        radius, half = model.geom_size[g, 0], model.geom_size[g, 1]
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            axis = data.geom_xmat[g].reshape(3, 3)[:, 2]
            z = data.geom_xpos[g, 2] - abs(axis[2]) * half - radius
        elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            z = data.geom_xpos[g, 2] - radius
        else:
            continue
        lowest = min(lowest, z)
    return pose.floor_z_m + pose.clearance_m - lowest


def robot_cfg(pose: KneelPose) -> EntityCfg:
    height = kneel_height(pose)
    cfg = get_g1_robot_cfg()
    cfg.spec_fn = lambda: _fixed_spec(pose, height)
    cfg.init_state = EntityCfg.InitialStateCfg(joint_pos=dict(pose.joint_pos))
    return cfg


def arm_joint_names(side: str) -> tuple[str, ...]:
    return tuple(f"{side}_{j}_joint" for j in ARM_JOINTS)

"""mjlab scene with the fixed-base G1, tactile skin and the static environment.

Each control step returns link-level observations for the map:

* ``ContactEvent`` for every sensorized arm capsule in loaded contact with the
  environment (position, surface normal pointing out of the environment, force);
* ``LinkSweep`` for every sensorized capsule (pose and whether it touched);
* ``UnsensedContact`` for upper-body geoms without skin that touch the environment.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from mjlab.entity import EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import Simulation, SimulationCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import g1_arm_tactile_sensor_cfgs

from ..map.fusion import Capsule, ContactEvent, LinkSweep
from .robot import SENSED_GEOMS, UNSENSED_GEOMS, KneelPose, robot_cfg
from .tunnel import TUNNEL_BODY, StaticScene, environment_spec


@dataclass(frozen=True)
class UnsensedContact:
    t_s: float
    geom: str
    force_n: float


@dataclass
class StepObservation:
    t_s: float
    contacts: list[ContactEvent]
    sweeps: list[LinkSweep]
    unsensed: list[UnsensedContact]
    link_force_n: dict[str, float]


def _env_match():
    return ContactMatch(mode="body", pattern=TUNNEL_BODY, entity="environment")


def scene_cfg(scene: StaticScene, pose: KneelPose) -> SceneCfg:
    """Robot, environment and sensors; shared by the GPU rig and CPU-only replay."""
    sensors = (
        ContactSensorCfg(name="sensed_contact", primary=ContactMatch(mode="geom", pattern=SENSED_GEOMS, entity="robot"),
                         secondary=_env_match(), fields=("found", "force", "pos", "normal"), reduce="maxforce"),
        ContactSensorCfg(name="sensed_net", primary=ContactMatch(mode="geom", pattern=SENSED_GEOMS, entity="robot"),
                         secondary=_env_match(), fields=("found", "force"), reduce="netforce"),
        ContactSensorCfg(name="unsensed_contact", primary=ContactMatch(mode="geom", pattern=UNSENSED_GEOMS, entity="robot"),
                         secondary=_env_match(), fields=("found", "force"), reduce="netforce"),
        *g1_arm_tactile_sensor_cfgs(),
    )
    return SceneCfg(num_envs=1, env_spacing=0.0, sensors=sensors, entities={
        "robot": robot_cfg(pose),
        "environment": EntityCfg(spec_fn=lambda: environment_spec(scene.boxes)),
    })


def build_model(scene: StaticScene, pose: KneelPose | None = None) -> mujoco.MjModel:
    """Compile the same MjModel the rig simulates, without MuJoCo-Warp (for replay and viewing)."""
    return Scene(scene_cfg(scene, pose or KneelPose()), "cpu").compile()


class TactileRig:
    def __init__(self, scene: StaticScene, pose: KneelPose | None = None, device: str | None = None,
                 contact_threshold_n: float = 0.5, contact_sigma_m: float = 0.01, control_substeps: int = 5):
        self.static_scene = scene
        self.pose = pose or KneelPose()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.contact_threshold_n = contact_threshold_n
        self.contact_sigma_m = contact_sigma_m
        self.control_substeps = control_substeps
        cfg = scene_cfg(scene, self.pose)
        self.scene = Scene(cfg, self.device)
        model = self.scene.compile()
        self.sim = Simulation(num_envs=1, cfg=SimulationCfg(njmax=600, nconmax=200), model=model, device=self.device)
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        if self.scene.sensor_context is not None:
            self.sim.set_sensor_context(self.scene.sensor_context)
        self.robot = self.scene["robot"]
        self.sim.reset()
        self.scene.reset()
        self.robot.write_joint_state_to_sim(self.robot.data.default_joint_pos, self.robot.data.default_joint_vel)
        self.sim.forward()
        self.t_s = 0.0
        m = self.sim.mj_model
        self._sensed_ids = [m.geom(f"robot/{g}").id for g in SENSED_GEOMS]
        self._capsule_size = {g: m.geom_size[i, :2].copy() for g, i in zip(SENSED_GEOMS, self._sensed_ids)}
        geom_names = list(self.robot.geom_names)
        self._sensed_local = [geom_names.index(g) for g in SENSED_GEOMS]
        self._targets = self.robot.data.default_joint_pos.clone()

    @property
    def joint_names(self):
        return self.robot.joint_names

    def joint_index(self, names):
        return [self.robot.joint_names.index(n) for n in names]

    def current_joint_pos(self, names):
        return self.robot.data.joint_pos[0, self.joint_index(names)].cpu().numpy()

    def qpos(self) -> np.ndarray:
        return self.sim.data.qpos[0].cpu().numpy().copy()

    def home_joint_pos(self, names):
        """Default (kneeling) pose of the named joints; reaches start and end there."""
        return self.robot.data.default_joint_pos[0, self.joint_index(names)].cpu().numpy()

    def hand_distance(self, side, point_w) -> float:
        d = self.sync_mj_data()
        hand = d.geom_xpos[self.sim.mj_model.geom(f"robot/{side}_hand_collision").id]
        return float(np.linalg.norm(hand - np.asarray(point_w)))

    def set_targets(self, names, values):
        idx = self.joint_index(names)
        self._targets[0, idx] = torch.as_tensor(np.asarray(values), dtype=self._targets.dtype, device=self.device)

    def step(self) -> StepObservation:
        """Advance one control step (``control_substeps`` physics steps) and read the sensors."""
        dt = self.sim.mj_model.opt.timestep
        self.robot.set_joint_position_target(self._targets)
        for _ in range(self.control_substeps):
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(dt)
            self.t_s += dt
        self.sim.sense()
        return self.observe()

    def observe(self) -> StepObservation:
        detail = self.scene["sensed_contact"].data
        net = self.scene["sensed_net"].data
        unsensed = self.scene["unsensed_contact"].data
        found = detail.found[0].cpu().numpy()
        pos = detail.pos[0].cpu().numpy()
        normal = detail.normal[0].cpu().numpy()
        net_force = torch.linalg.norm(net.force[0], dim=-1).cpu().numpy()
        geom_pos = self.robot.data.geom_pos_w[0, self._sensed_local].cpu().numpy()
        geom_quat = self.robot.data.geom_quat_w[0, self._sensed_local].cpu().numpy()
        contacts, sweeps, link_force = [], [], {}
        for k, geom in enumerate(SENSED_GEOMS):
            force = float(net_force[k])
            link_force[geom] = force
            touching = bool(found[k] > 0) and force >= self.contact_threshold_n
            if touching:
                # Sensor normal points robot -> environment; store the surface normal facing the robot.
                contacts.append(ContactEvent(self.t_s, geom, pos[k].copy(), -normal[k], force, self.contact_sigma_m))
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, geom_quat[k])
            axis = rot.reshape(3, 3)[:, 2]
            radius, half = self._capsule_size[geom]
            capsule = Capsule(geom_pos[k] - half * axis, geom_pos[k] + half * axis, float(radius))
            sweeps.append(LinkSweep(self.t_s, geom, capsule, contacted=bool(found[k] > 0)))
        unsensed_force = torch.linalg.norm(unsensed.force[0], dim=-1).cpu().numpy()
        violations = [UnsensedContact(self.t_s, g, float(f)) for g, n, f in
                      zip(UNSENSED_GEOMS, unsensed.found[0].cpu().numpy(), unsensed_force) if n > 0]
        return StepObservation(self.t_s, contacts, sweeps, violations, link_force)

    def sync_mj_data(self) -> mujoco.MjData:
        """Copy the GPU state into ``sim.mj_data`` for rendering or inspection."""
        import mujoco_warp as mjwarp
        mjwarp.get_data_into(self.sim.mj_data, self.sim.mj_model, self.sim.wp_data)
        return self.sim.mj_data

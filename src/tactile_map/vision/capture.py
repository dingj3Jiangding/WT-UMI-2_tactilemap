"""Head-camera RGB-D capture of the kneeling G1 in a static scene, written as an rgbd2voxel sequence.

The robot is the same mjlab model and kneeling pose as the tactile simulation.
It looks around by turning its waist (the G1 has no neck), which also moves its
arms. Robot pixels are found from MuJoCo segmentation and set to zero depth
(rgbd2voxel's convention for "no evidence"), so the robot's own body occludes
the camera: space behind its arms stays unknown instead of being carved free.
Held-out views come from a camera outside the robot with the robot hidden and
are used by rgbd2voxel for evaluation only.

The capture is kinematic (joint positions set directly, no physics stepping).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from wtumi_recon.sequence import SequenceWriter

from ..sim.rig import build_model
from ..sim.robot import HEAD_CAMERA, KneelPose
from ..sim.tunnel import StaticScene

CV_FROM_GL = np.diag([1.0, -1.0, -1.0])  # MuJoCo/OpenGL camera (x right, y up, -z forward) -> OpenCV


@dataclass(frozen=True)
class LookView:
    """One integration view: waist yaw/pitch offsets (degrees) from the kneeling pose."""

    id: str
    waist_yaw_deg: float = 0.0
    waist_pitch_deg: float = 0.0


@dataclass(frozen=True)
class HeldOutView:
    id: str
    eye: tuple[float, float, float]
    target: tuple[float, float, float]


def looks_from_scene(scene: StaticScene):
    """Integration views from scene.yaml ``trajectory``: waist yaw = head yaw, waist pitch = -head pitch."""
    looks = []
    for frame in scene.config["trajectory"]:
        if any(abs(v) > 1e-9 for v in frame["position_m"]) or abs(frame["yaw_degrees"]) > 1e-9:
            raise ValueError("the kneeling robot does not move: trajectory position_m and yaw_degrees must be zero")
        looks.append(LookView(frame["id"], frame.get("head_yaw_degrees", 0.0), -frame.get("head_pitch_degrees", 0.0)))
    return tuple(looks)


def held_out_from_scene(scene: StaticScene):
    return tuple(HeldOutView(v["id"], tuple(v["eye"]), tuple(v["target"])) for v in scene.config["held_out"])


@dataclass
class CaptureResult:
    manifest: Path
    frames: list[dict] = field(default_factory=list)


def _intrinsics(width, height, fovy_deg):
    f = height / (2 * np.tan(np.radians(fovy_deg) / 2))
    return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])


def _pose_from_gl(position, right, up, forward):
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, -up, forward])
    pose[:3, 3] = position
    return pose


def _render(renderer, data, camera, option, depth_trunc_m, far_m):
    renderer.disable_depth_rendering()
    renderer.disable_segmentation_rendering()
    renderer.update_scene(data, camera=camera, scene_option=option)
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    depth = renderer.render().astype(np.float32, copy=True)
    renderer.disable_depth_rendering()
    renderer.enable_segmentation_rendering()
    segmentation = renderer.render().copy()
    renderer.disable_segmentation_rendering()
    gl = renderer.scene.camera[0]
    forward, up = np.array(gl.forward, float), np.array(gl.up, float)
    pose = _pose_from_gl(np.array(gl.pos, float), np.cross(forward, up), up, forward)
    invalid = ~np.isfinite(depth) | (depth <= 0) | (depth >= depth_trunc_m) | (depth >= far_m * (1 - 1e-5))
    depth[invalid] = 0
    rgb[invalid] = 0
    return rgb, depth, segmentation, pose


def capture_sequence(scene: StaticScene, output_dir, pose: KneelPose | None = None, looks=None,
                     held_out=None, progress=None) -> CaptureResult:
    """Render the head camera at each look and write an rgbd2voxel ``wtumi-rgbd-sequence-v1``.

    Views default to the scene's ``trajectory`` and ``held_out`` lists.
    """
    pose = pose or KneelPose()
    looks = looks_from_scene(scene) if looks is None else looks
    held_out = held_out_from_scene(scene) if held_out is None else held_out
    cam_cfg = scene.config["camera"]
    width, height, fovy = int(cam_cfg["width"]), int(cam_cfg["height"]), float(cam_cfg["fovy_degrees"])
    depth_trunc = float(cam_cfg["depth_trunc_m"])
    model = build_model(scene, pose)
    camera_id = model.cam(f"robot/{HEAD_CAMERA}").id
    model.cam_fovy[camera_id] = fovy
    model.vis.global_.fovy = fovy  # free (held-out) camera uses the same calibration
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    far = float(model.vis.map.zfar * model.stat.extent)
    data = mujoco.MjData(model)
    robot_bodies = np.array([b for b in range(model.nbody) if (model.body(b).name or "").startswith("robot/")])
    robot_geoms = np.flatnonzero(np.isin(model.geom_bodyid, robot_bodies))
    waist = {name: model.jnt_qposadr[model.joint(f"robot/waist_{name}_joint").id] for name in ("yaw", "pitch")}

    K = _intrinsics(width, height, fovy)
    metadata = {
        "producer": "tactile_map.vision.capture", "mujoco_version": mujoco.__version__,
        "scene": scene.path, "world_up": [0, 0, 1], "world_unit": "metre",
        "robot_model": "unitree_g1 (mjlab tactile_arm fork), fixed base, kneeling",
        "head_camera": {"parent": "torso_link", "pos_torso_m": list(pose.camera_pos_torso_m),
                        "pitch_up_deg": pose.camera_pitch_up_deg, "fovy_deg": fovy},
        "look_definition": "integration views turn the waist (yaw/pitch offsets in degrees) from the kneeling pose",
        "mask_source": "MuJoCo segmentation; every geom of a robot/ body excluded (zero depth) before map integration",
        "depth_source": "Metric camera-Z depth; invalid returns and robot pixels are zero",
        "held_out_policy": "Robot hidden (geom groups 2-3 off); evaluation only",
        "pose_source": "Exact simulator camera poses; no estimated localization",
    }
    out = Path(output_dir)
    writer = SequenceWriter(out, {"width": width, "height": height, "K": K.tolist(), "depth_trunc_m": depth_trunc},
                            scene.config["scene_name"], "simulator_ground_truth", metadata)
    result = CaptureResult(manifest=out / "manifest.json")
    observe = mujoco.MjvOption()                     # robot visible (it occludes), environment visible
    evaluate = mujoco.MjvOption()
    evaluate.geomgroup[1:6] = 0                       # environment only (group 0)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for index, look in enumerate(looks):
            if progress:
                progress(f"look {index + 1}/{len(looks)}: {look.id}")
            mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
            data.qpos[waist["yaw"]] += np.radians(look.waist_yaw_deg)
            data.qpos[waist["pitch"]] += np.radians(look.waist_pitch_deg)
            mujoco.mj_forward(model, data)
            rgb, depth, segmentation, _ = _render(renderer, data, camera_id, observe, depth_trunc, far)
            robot = (segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(segmentation[:, :, 0], robot_geoms)
            rgb[robot], depth[robot] = 0, 0
            T_wc = np.eye(4)
            T_wc[:3, :3] = data.cam_xmat[camera_id].reshape(3, 3) @ CV_FROM_GL
            T_wc[:3, 3] = data.cam_xpos[camera_id]
            writer.add_frame(look.id, "integration", rgb, depth, T_wc, 0.1 * index)
            result.frames.append({"id": look.id, "split": "integration", "robot_pixel_fraction": float(robot.mean()),
                                  "valid_pixel_fraction": float((depth > 0).mean()), "T_wc": T_wc.tolist(),
                                  "waist_yaw_deg": look.waist_yaw_deg, "waist_pitch_deg": look.waist_pitch_deg})
        mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
        mujoco.mj_forward(model, data)
        for index, view in enumerate(held_out):
            if progress:
                progress(f"held-out {index + 1}/{len(held_out)}: {view.id}")
            eye, target = np.asarray(view.eye, float), np.asarray(view.target, float)
            offset = eye - target
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = target
            cam.distance = float(np.linalg.norm(offset))
            cam.azimuth = float(np.degrees(np.arctan2(offset[1], offset[0])) + 180)
            cam.elevation = float(-np.degrees(np.arcsin(offset[2] / np.linalg.norm(offset))))
            rgb, depth, _, T_wc = _render(renderer, data, cam, evaluate, depth_trunc, far)
            writer.add_frame(view.id, "held_out", rgb, depth, T_wc, 10.0 + 0.1 * index)
            result.frames.append({"id": view.id, "split": "held_out", "valid_pixel_fraction": float((depth > 0).mean()),
                                  "T_wc": T_wc.tolist()})
    writer.finish()
    return result


def scene_sha256(scene: StaticScene) -> str:
    return hashlib.sha256(Path(scene.path).read_bytes()).hexdigest()

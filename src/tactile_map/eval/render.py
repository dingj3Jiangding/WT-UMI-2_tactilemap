"""Draw the tactile map into MuJoCo scenes: offscreen snapshots, video frames and viewer overlays.

Offscreen rendering needs an OpenGL backend; on a headless Linux machine set
``MUJOCO_GL=egl``. The interactive viewer needs a display (GLFW).
"""

from __future__ import annotations

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..map.voxel_map import GridSpec, TactileVoxelMap

# Eye and look-at points in world coordinates for the low tunnel (robot at the origin facing +Y).
VIEWS = {
    "oblique": ((1.0, 1.45, 1.35), (-0.12, 0.25, 0.45)),
    "side": ((1.75, 0.25, 0.65), (-0.1, 0.25, 0.5)),
}
# Environment geoms drawn see-through so the robot stays visible.
SEE_THROUGH = ("right_wall", "ceiling_high", "ceiling_low")
FREE_RGBA = np.array([0.30, 0.69, 0.49, 0.30], dtype=np.float32)
OCCUPIED_RGBA = np.array([0.82, 0.18, 0.25, 0.95], dtype=np.float32)
CONTACT_RGBA = np.array([0.08, 0.08, 0.08, 1.0], dtype=np.float32)
FORCE_RGBA = np.array([0.95, 0.55, 0.05, 1.0], dtype=np.float32)
ARROW_M_PER_N = 0.008


def make_see_through(model: mujoco.MjModel, alpha: float = 0.12):
    for name in SEE_THROUGH:
        model.geom_rgba[model.geom(f"environment/{name}").id, 3] = alpha


def free_camera(view: str) -> mujoco.MjvCamera:
    eye, target = (np.asarray(v, dtype=float) for v in VIEWS[view])
    offset = eye - target
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = target
    cam.distance = float(np.linalg.norm(offset))
    cam.azimuth = float(np.degrees(np.arctan2(offset[1], offset[0])) + 180)
    cam.elevation = float(-np.degrees(np.arcsin(offset[2] / np.linalg.norm(offset))))
    return cam


def visible_cells(grid: GridSpec, flat, kind):
    """Collapse a change list into free and occupied cell centres (occupied wins)."""
    flat, kind = np.asarray(flat), np.asarray(kind)
    occupied = np.unique(flat[kind == 1])
    free = np.setdiff1d(np.unique(flat[kind == 0]), occupied, assume_unique=True)
    centers = lambda f: grid.center(np.stack(np.unravel_index(f, grid.shape), axis=1)) if len(f) else np.empty((0, 3))
    return centers(free), centers(occupied)


def map_cells(tmap: TactileVoxelMap):
    occupied = tmap.tactile_hit_count > 0
    free = (tmap.tactile_free_count > 0) & ~occupied
    return tmap.spec.center(np.argwhere(free)), tmap.spec.center(np.argwhere(occupied))


def add_overlay(scene: mujoco.MjvScene, voxel_size_m: float, free_centers=(), occupied_centers=(),
                contacts=None):
    """Append cubes for tactile cells and, for ``contacts=(pos, normal, force)``, contact dots and force arrows."""
    eye = np.eye(3).ravel()

    def add(kind, size, pos, rgba):
        if scene.ngeom >= scene.maxgeom:
            return None
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, kind, size, pos, eye, rgba)
        scene.ngeom += 1
        return geom

    half = np.full(3, voxel_size_m * 0.45)
    for center in free_centers:
        add(mujoco.mjtGeom.mjGEOM_BOX, half, center, FREE_RGBA)
    for center in occupied_centers:
        add(mujoco.mjtGeom.mjGEOM_BOX, half, center, OCCUPIED_RGBA)
    if contacts is not None:
        for pos, normal, force in zip(*contacts):
            add(mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.008), pos, CONTACT_RGBA)
            geom = add(mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), FORCE_RGBA)
            if geom is not None:
                tip = np.asarray(pos) + np.asarray(normal) * min(force * ARROW_M_PER_N, 0.3)
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.006, np.asarray(pos, float), tip)


def label(image: Image.Image, text: str, font=None) -> Image.Image:
    font = font or ImageFont.load_default(size=22)
    draw = ImageDraw.Draw(image)
    box = draw.textbbox((10, 8), text, font=font)
    draw.rectangle((box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4), fill=(255, 255, 255))
    draw.text((10, 8), text, fill=(20, 20, 20), font=font)
    return image


class SnapshotRenderer:
    """Still images of a live rig (used by ``run_scripted_probe.py --snapshots``)."""

    def __init__(self, rig, width: int = 640, height: int = 480, max_geom: int = 40000):
        self.rig = rig
        make_see_through(rig.sim.mj_model)
        self.renderer = mujoco.Renderer(rig.sim.mj_model, height, width, max_geom=max_geom)
        self.option = mujoco.MjvOption()

    def render(self, view: str = "oblique", text: str = "", tmap: TactileVoxelMap | None = None,
               contact_points=None) -> Image.Image:
        self.renderer.update_scene(self.rig.sync_mj_data(), free_camera(view), self.option)
        free, occupied = map_cells(tmap) if tmap is not None else ((), ())
        contacts = None
        if contact_points is not None and len(contact_points):
            points = np.asarray(contact_points).reshape(-1, 3)
            contacts = (points, np.zeros_like(points), np.zeros(len(points)))
        voxel = tmap.spec.voxel_size_m if tmap is not None else 0.025
        add_overlay(self.renderer.scene, voxel, free, occupied, contacts)
        image = Image.fromarray(self.renderer.render().copy())
        return label(image, text) if text else image


def tile(images, columns: int) -> Image.Image:
    width, height = images[0].size
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * height), (255, 255, 255))
    for i, image in enumerate(images):
        sheet.paste(image, ((i % columns) * width, (i // columns) * height))
    return sheet

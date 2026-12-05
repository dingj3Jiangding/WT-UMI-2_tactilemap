"""High-frame-rate MP4 of a recorded run: two 3D views over a live status panel.

Frames are rendered from ``trajectory.npz`` with plain MuJoCo, so the video's
frame rate is independent of the control rate (joint positions are
interpolated between recorded steps).
"""

from __future__ import annotations

from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..sim.recording import Trajectory
from .render import add_overlay, free_camera, make_see_through, visible_cells

PHASE_COLORS = {"settle": (150, 150, 150), "move": (66, 133, 244), "probe": (230, 145, 30),
                "hold": (200, 60, 70), "retreat": (110, 110, 180)}
TARGET_COLORS = [(66, 133, 244), (52, 168, 83), (230, 145, 30), (171, 71, 188), (0, 150, 160), (200, 60, 70)]
LINK_LABELS = {"shoulder_yaw_collision": "upper arm", "elbow_yaw_collision": "forearm",
               "wrist_collision": "wrist", "hand_collision": "hand"}


def _font(size):
    return ImageFont.load_default(size=size)


class VideoComposer:
    def __init__(self, model: mujoco.MjModel, trajectory: Trajectory, width: int = 1920, height: int = 1080,
                 views=("oblique", "side"), stop_force_n: float = 20.0, title: str = "Tactile probing in a low tunnel"):
        self.model, self.traj = model, trajectory
        self.width, self.height = width, height
        self.views = views
        self.view_w, self.view_h = width // len(views), int(height * 2 / 3)
        self.hud_h = height - self.view_h
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.view_w)
        model.vis.global_.offheight = max(model.vis.global_.offheight, self.view_h)
        make_see_through(model)
        self.data = mujoco.MjData(model)
        self.renderer = mujoco.Renderer(model, self.view_h, self.view_w, max_geom=40000)
        self.option = mujoco.MjvOption()
        self.cameras = {v: free_camera(v) for v in views}
        self.stop_force_n, self.title = stop_force_n, title
        d = trajectory.data
        self.contact_steps = d["contact_step"]
        self.unexpected_steps = d["contact_step"][d["contact_unexpected"]]
        self.unsensed_cum = np.cumsum(d["unsensed_contacts"])
        self.segments = self._segments()
        self.fonts = {k: _font(s) for k, s in (("title", 34), ("big", 28), ("body", 22), ("small", 18))}

    def _segments(self):
        target, t = self.traj.data["target"], self.traj.t
        segments = []
        for index in sorted(set(target.tolist()) - {-1}):
            steps = np.flatnonzero(target == index)
            segments.append((index, float(t[steps[0]]), float(t[steps[-1]])))
        return segments

    def frame(self, t: float) -> np.ndarray:
        traj = self.traj
        step = traj.step_at(t)
        self.data.qpos[:] = traj.qpos_at(t)
        mujoco.mj_forward(self.model, self.data)
        free, occupied = visible_cells(traj.grid, *traj.cells_until(step))
        contacts = traj.contacts_at(step)
        canvas = Image.new("RGB", (self.width, self.height), (250, 250, 250))
        for i, view in enumerate(self.views):
            self.renderer.update_scene(self.data, self.cameras[view], self.option)
            add_overlay(self.renderer.scene, traj.grid.voxel_size_m, free, occupied, contacts)
            canvas.paste(Image.fromarray(self.renderer.render()), (i * self.view_w, 0))
        self._hud(canvas, t, step, len(free), len(occupied))
        return np.asarray(canvas)

    def _hud(self, canvas, t, step, n_free, n_occupied):
        d, traj, f = self.traj.data, self.traj, self.fonts
        draw = ImageDraw.Draw(canvas)
        top = self.view_h
        draw.rectangle((0, top, self.width, self.height), fill=(250, 250, 250))
        draw.line((0, top, self.width, top), fill=(200, 200, 200), width=2)
        target = int(d["target"][step])
        phase = traj.phase_names[int(d["phase"][step])]
        # Left column: what is happening.
        x, y = 30, top + 18
        draw.text((x, y), self.title, fill=(25, 25, 25), font=f["title"])
        draw.text((x, y + 50), f"t = {t:6.2f} s", fill=(60, 60, 60), font=f["big"])
        probe = f"probe {target + 1}/{len(traj.target_names)}: {traj.target_names[target]}" if target >= 0 else "settling"
        draw.text((x, y + 92), probe, fill=(25, 25, 25), font=f["body"])
        color = PHASE_COLORS.get(phase, (120, 120, 120))
        draw.rounded_rectangle((x, y + 130, x + 150, y + 162), radius=8, fill=color)
        draw.text((x + 12, y + 134), phase, fill=(255, 255, 255), font=f["body"])
        draw.text((x, y + 178), f"stop: link force > {self.stop_force_n:.0f} N or unexpected contact",
                  fill=(110, 110, 110), font=f["small"])
        # Middle column: force on each sensorized link.
        x0, bar_x, bar_w = 640, 790, 380
        draw.text((x0, top + 18), "Sensorized link force (N)", fill=(25, 25, 25), font=f["body"])
        forces = d["link_force_n"][step]
        scale = bar_w / (1.5 * self.stop_force_n)
        for k, (name, force) in enumerate(zip(traj.link_names, forces)):
            yy = top + 56 + k * 27
            side, part = name.split("_", 1)
            draw.text((x0, yy - 2), f"{side[0].upper()} {LINK_LABELS.get(part, part)}", fill=(60, 60, 60), font=f["small"])
            draw.rectangle((bar_x, yy, bar_x + bar_w, yy + 18), fill=(232, 232, 232))
            if force > 0.05:
                fill = (200, 60, 70) if force > self.stop_force_n else (230, 145, 30)
                draw.rectangle((bar_x, yy, bar_x + min(force * scale, bar_w), yy + 18), fill=fill)
            draw.text((bar_x + bar_w + 10, yy - 2), f"{force:5.1f}", fill=(60, 60, 60), font=f["small"])
        limit_x = bar_x + self.stop_force_n * scale
        draw.line((limit_x, top + 50, limit_x, top + 56 + 8 * 27), fill=(200, 60, 70), width=2)
        # Right column: map counters.
        x1 = 1310
        n_contacts = int(np.searchsorted(self.contact_steps, step, side="right"))
        n_unexpected = int(np.searchsorted(self.unexpected_steps, step, side="right"))
        rows = (("tactile free cells", n_free, (52, 140, 90)), ("tactile occupied cells", n_occupied, (200, 50, 65)),
                ("tactile cells (free + occupied)", n_free + n_occupied, (40, 40, 40)), ("contact readings", n_contacts, (40, 40, 40)),
                ("unexpected contacts", n_unexpected, (40, 40, 40)),
                ("unsensed-link contacts", int(self.unsensed_cum[step]), (40, 40, 40)))
        draw.text((x1, top + 18), f"Tactile map ({traj.grid.voxel_size_m * 100:.1f} cm cells)", fill=(25, 25, 25), font=f["body"])
        for k, (name, value, color) in enumerate(rows):
            yy = top + 56 + k * 33
            draw.text((x1, yy), name, fill=(80, 80, 80), font=f["body"])
            draw.text((x1 + 400, yy), f"{value:6d}", fill=color, font=f["body"])
        # Timeline of probes with a cursor.
        y_line, x_start, x_end = self.height - 34, 30, self.width - 30
        span = max(traj.duration_s, 1e-6)
        draw.rectangle((x_start, y_line, x_end, y_line + 18), fill=(225, 225, 225))
        for index, t_start, t_end in self.segments:
            a = x_start + (x_end - x_start) * t_start / span
            b = x_start + (x_end - x_start) * t_end / span
            draw.rectangle((a, y_line, b, y_line + 18), fill=TARGET_COLORS[index % len(TARGET_COLORS)])
            draw.text((a + 4, y_line - 22), traj.target_names[index], fill=(90, 90, 90), font=f["small"])
        cursor = x_start + (x_end - x_start) * min(t / span, 1.0)
        draw.line((cursor, y_line - 4, cursor, y_line + 22), fill=(20, 20, 20), width=3)


def write_video(composer: VideoComposer, path, fps: int = 60, speed: float = 1.0, crf: int = 18, progress=None):
    """Encode frames at ``fps`` covering the whole run; ``speed`` > 1 plays faster than real time."""
    duration = composer.traj.duration_s
    count = int(np.floor(duration / speed * fps)) + 1
    writer = imageio_ffmpeg.write_frames(str(Path(path)), (composer.width, composer.height), fps=fps, codec="libx264",
                                         pix_fmt_out="yuv420p", quality=None, macro_block_size=8,
                                         output_params=["-crf", str(crf), "-preset", "medium"], ffmpeg_log_level="error")
    writer.send(None)
    for i in range(count):
        writer.send(np.ascontiguousarray(composer.frame(min(i * speed / fps, duration))))
        if progress is not None:
            progress(i + 1, count)
    writer.close()
    return count

"""Run the scripted probes in the low tunnel and write the tactile map, recording and evaluation.

Examples:
    python scripts/run_scripted_probe.py --output runs/demo
    python scripts/run_scripted_probe.py --output runs/live --viewer             # watch live in MuJoCo
    python scripts/run_scripted_probe.py --output runs/with_vision --occupancy path/to/occupancy.npz
    MUJOCO_GL=egl python scripts/run_scripted_probe.py --output runs/pictures --snapshots

Afterwards:
    MUJOCO_GL=egl python scripts/render_video.py runs/demo                       # 1080p60 MP4
    python scripts/view_probe.py runs/demo                                       # replay in MuJoCo
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import socket
import subprocess
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

from tactile_map.eval.index import build_index
from tactile_map.eval.metrics import tactile_metrics
from tactile_map.eval.viz import save_ply, save_projections
from tactile_map.map import TactileVoxelMap
from tactile_map.sim.probe_script import DEFAULT_TARGETS, ProbeRecord, ReachLog, run_probe, settle
from tactile_map.sim.recording import RunRecorder
from tactile_map.sim.rig import TactileRig
from tactile_map.sim.tunnel import load_static_scene

ROOT = Path(__file__).resolve().parents[1]
RGBD2VOXEL = ROOT.parent / "WT-UMI-2_rgbd2voxel"
MJLAB_COMMIT = "4ce3a21acc0c3d4dff50e56f0863c82df71b38c6"


def _git(path):
    try:
        commit = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(path), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default=str(ROOT / "scenes" / "low_tunnel"))
    parser.add_argument("--output", required=True, help="new directory; an existing one is never overwritten")
    parser.add_argument("--occupancy", help="optional rgbd2voxel occupancy.npz used as the visual layer")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--stop-force", type=float, default=20.0, help="force limit per link, N")
    parser.add_argument("--settle-s", type=float, default=0.5, help="settling time before the first probe")
    parser.add_argument("--viewer", action="store_true", help="watch the run live in the MuJoCo viewer (needs a display)")
    parser.add_argument("--viewer-speed", type=float, default=1.0, help="live viewer playback speed (1 = real time)")
    parser.add_argument("--snapshots", action="store_true",
                        help="also render snapshots.png (each probe's deepest point, then the map); needs OpenGL")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    scene = load_static_scene(args.scene)
    if args.occupancy:
        tmap = TactileVoxelMap.from_occupancy(args.occupancy)
        if not tmap.spec.matches(scene.grid):
            raise SystemExit("occupancy grid does not match the scene's reconstruction/occupancy settings")
    else:
        tmap = TactileVoxelMap(scene.grid)
    rig = TactileRig(scene, device=args.device)
    record = ProbeRecord()
    recorder = RunRecorder(scene.grid, [t.name for t in DEFAULT_TARGETS])
    callbacks = [recorder.on_step]
    live = None
    if args.viewer:
        from tactile_map.eval.viewer import LiveViewer
        live = LiveViewer(rig, tmap, speed=args.viewer_speed)
        callbacks.append(live.on_step)

    def on_step(*step_args):
        for callback in callbacks:
            callback(*step_args)

    snapshots, renderer = [], None
    if args.snapshots:
        from tactile_map.eval.render import SnapshotRenderer
        renderer = SnapshotRenderer(rig)

    def snapshot(rig, log):
        if renderer is not None:
            points = np.array([r[2:5] for r in record.contact_rows]).reshape(-1, 3)
            snapshots.append(renderer.render("oblique", f"{len(snapshots) + 1}. {log.target}: {log.stop_reason}",
                                             contact_points=points))

    settle_log = ReachLog("settle")
    settle(rig, tmap, record, args.settle_s, settle_log, on_step)
    for index, target in enumerate(DEFAULT_TARGETS):
        recorder.target_index = index
        log = run_probe(rig, tmap, target, record, stop_force_n=args.stop_force, on_step=on_step,
                        on_turnaround=snapshot)
        record.reaches.append(log)
        print(f"{target.name:24s} {log.stop_reason:18s} contacts={log.contacts:3d} "
              f"max_force={log.max_force_n:5.1f} N  free+={log.newly_free_cells:4d}  occupied+={log.newly_occupied_cells:3d}")
    if live is not None:
        live.close()

    contact_points = np.array([row[2:5] for row in record.contact_rows], dtype=np.float64).reshape(-1, 3)
    metrics = tactile_metrics(tmap, scene.boxes, contact_points)
    metrics["unexpected_contacts"] = int(sum(r[9] for r in record.contact_rows))
    metrics["unexpected_stops"] = sum(r.stop_reason == "unexpected_contact" for r in record.reaches)
    metrics["visual_layer"] = bool(args.occupancy)
    tmap.save_tactile(output / "tactile_layer.npz")
    recorder.save(output / "trajectory.npz")
    rows = record.contact_rows
    np.savez_compressed(
        output / "events.npz",
        contact_t_s=np.array([r[0] for r in rows], dtype=np.float64),
        contact_link=np.array([r[1] for r in rows], dtype=np.str_),
        contact_pos_w=contact_points,
        contact_normal_w=np.array([r[5:8] for r in rows], dtype=np.float64).reshape(-1, 3),
        contact_force_n=np.array([r[8] for r in rows], dtype=np.float64),
        contact_unexpected=np.array([r[9] for r in rows], dtype=bool),
        unsensed_t_s=np.array([r[0] for r in record.unsensed_rows], dtype=np.float64),
        unsensed_geom=np.array([r[1] for r in record.unsensed_rows], dtype=np.str_),
        unsensed_force_n=np.array([r[2] for r in record.unsensed_rows], dtype=np.float64),
    )
    unexpected_points = contact_points[np.array([r[9] for r in rows], dtype=bool)] if rows else contact_points
    save_projections(tmap, scene.boxes, output / "projections.png", contact_points, title=Path(args.scene).name,
                     unexpected_points=unexpected_points)
    save_ply(tmap, output / "tactile_cells.ply")
    if renderer is not None:
        from tactile_map.eval.render import tile
        snapshots.append(renderer.render("oblique", "tactile map (green free, red occupied)", tmap=tmap))
        snapshots.append(renderer.render("side", "tactile map, side view", tmap=tmap))
        tile(snapshots, columns=3).save(output / "snapshots.png")
    gpu = ""
    if rig.device.startswith("cuda"):
        import torch
        gpu = torch.cuda.get_device_name(0)
    manifest = {
        "schema_version": 3,
        "run_name": output.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "gpu": gpu,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "scene": str(Path(scene.path).resolve()),
        "scene_boxes": [dataclasses.asdict(b) for b in scene.boxes],
        "grid": {"origin_m": list(scene.grid.origin_m), "voxel_size_m": scene.grid.voxel_size_m,
                 "resolution": scene.grid.resolution},
        "visual_layer": str(Path(args.occupancy).resolve()) if args.occupancy else None,
        "settings": {"device": rig.device, "physics_dt_s": rig.sim.mj_model.opt.timestep,
                     "control_substeps": rig.control_substeps, "contact_threshold_n": rig.contact_threshold_n,
                     "contact_sigma_m": rig.contact_sigma_m, "stop_force_n": args.stop_force,
                     "settle_s": args.settle_s, "pose": dataclasses.asdict(rig.pose)},
        "targets": [dataclasses.asdict(t) for t in DEFAULT_TARGETS],
        "reaches": [dataclasses.asdict(r) for r in record.reaches],
        "settle_unsensed_contacts": settle_log.unsensed,
        "metrics": metrics,
        "map_summary": tmap.summary(),
        "simulated_s": round(rig.t_s, 3),
        "versions": {"tactile_map": _git(ROOT), "wtumi_recon": _git(RGBD2VOXEL),
                     "mjlab": {"version": metadata.version("mjlab"), "commit": MJLAB_COMMIT},
                     "mujoco": metadata.version("mujoco"), "mujoco_warp": metadata.version("mujoco-warp")},
        "elapsed_s": round(time.time() - started, 2),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, default=float) + "\n", encoding="utf-8")
    build_index(output.parent)
    print(json.dumps(metrics, indent=2))
    print(f"wrote {output} (index: {output.parent / 'index.csv'})")


if __name__ == "__main__":
    main()

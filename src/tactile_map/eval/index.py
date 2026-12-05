"""One-row-per-run summary table (``index.csv``) built from each run's ``manifest.json``.

The table is rebuilt from scratch by scanning run directories, so concurrent
cluster jobs never append to a shared file; the new file replaces the old one
atomically. It is small, so it is the first thing to look at (or download)
when comparing many runs.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = (
    "run", "created_utc", "host", "gpu", "slurm_job_id", "commit", "dirty", "scene", "visual_layer", "stop_force_n",
    "probes", "completed", "force_limit", "unexpected_stop", "unexpected_contacts", "max_force_n", "contact_readings",
    "unsensed_contacts",
    "tactile_occupied_cells", "occupied_within_one_cell", "tactile_free_cells", "free_false_rate",
    "unknown_resolved", "contact_distance_max_m", "simulated_s", "elapsed_s", "has_trajectory", "has_video", "size_mb",
)


def _size_mb(run: Path) -> float:
    return round(sum(f.stat().st_size for f in run.rglob("*") if f.is_file()) / 1e6, 3)


def _scene_name(path: str) -> str:
    """Bundle directory name for .../<name>/scene.yaml, else the file or directory name."""
    p = Path(path)
    return p.parent.name if p.name == "scene.yaml" else p.name


def manifest_row(run: Path) -> dict:
    run = Path(run)
    m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    reaches, metrics, settings = m.get("reaches", []), m.get("metrics", {}), m.get("settings", {})
    reasons = [r.get("stop_reason") for r in reaches]
    commit = (m.get("versions", {}).get("tactile_map") or {})
    # Runs written before created_utc existed fall back to the manifest's modification time.
    created = m.get("created_utc") or datetime.fromtimestamp(
        (run / "manifest.json").stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    return {
        "run": run.name,
        "created_utc": created,
        "host": m.get("host", ""),
        "gpu": m.get("gpu", ""),
        "slurm_job_id": m.get("slurm_job_id") or "",
        "commit": (commit.get("commit") or "")[:10],
        "dirty": commit.get("dirty", ""),
        "scene": _scene_name(m.get("scene", "")),
        "visual_layer": Path(m["visual_layer"]).parent.parent.name if m.get("visual_layer") else "",
        "stop_force_n": settings.get("stop_force_n", ""),
        "probes": len(reaches),
        "completed": reasons.count("completed"),
        "force_limit": reasons.count("force_limit"),
        "unexpected_stop": reasons.count("unexpected_contact"),
        "unexpected_contacts": metrics.get("unexpected_contacts", sum(r.get("unexpected", 0) for r in reaches)),
        "max_force_n": round(max((r.get("max_force_n", 0.0) for r in reaches), default=0.0), 2),
        "contact_readings": sum(r.get("contacts", 0) for r in reaches),
        "unsensed_contacts": sum(r.get("unsensed", 0) for r in reaches) + int(m.get("settle_unsensed_contacts", 0)),
        "tactile_occupied_cells": metrics.get("tactile_occupied_cells", ""),
        "occupied_within_one_cell": metrics.get("tactile_occupied_within_one_cell_of_truth", ""),
        "tactile_free_cells": metrics.get("tactile_free_cells", ""),
        "free_false_rate": metrics.get("tactile_free_false_rate", ""),
        "unknown_resolved": metrics.get("unknown_resolved_by_tactile", ""),
        "contact_distance_max_m": metrics.get("contact_distance_max_m", ""),
        "simulated_s": m.get("simulated_s", ""),
        "elapsed_s": m.get("elapsed_s", ""),
        "has_trajectory": (run / "trajectory.npz").exists(),
        "has_video": any(run.glob("*.mp4")),
        "size_mb": _size_mb(run),
    }


def build_index(runs_dir, name: str = "index.csv") -> Path:
    """Scan ``runs_dir/*/manifest.json`` and (re)write ``runs_dir/index.csv``, oldest run first."""
    runs_dir = Path(runs_dir)
    rows, skipped = [], []
    for manifest in sorted(runs_dir.glob("*/manifest.json")):
        try:
            rows.append(manifest_row(manifest.parent))
        except (OSError, ValueError, KeyError, TypeError):
            skipped.append(manifest.parent.name)
    rows.sort(key=lambda r: (r["created_utc"] or "", r["run"]))
    target = runs_dir / name
    fd, tmp = tempfile.mkstemp(dir=runs_dir, prefix=".index-", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    for name in skipped:
        print(f"index: skipped unreadable run {name}")
    return target


SHOWN = ("run", "created_utc", "scene", "visual_layer", "probes", "completed", "force_limit", "unexpected_stop",
         "max_force_n", "tactile_occupied_cells",
         "tactile_free_cells", "free_false_rate", "unknown_resolved", "has_trajectory", "has_video", "size_mb")


def format_index(path, columns=SHOWN) -> str:
    """Fixed-width text table of selected index columns."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return "(no runs)"
    columns = [c for c in columns if c in rows[0]]
    widths = {c: max(len(c), *(len(r[c]) for r in rows)) for c in columns}
    lines = ["  ".join(c.ljust(widths[c]) for c in columns)]
    lines += ["  ".join(r[c].ljust(widths[c]) for c in columns) for r in rows]
    return "\n".join(lines)

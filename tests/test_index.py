"""CPU checks for the per-run summary table."""

import csv
import json

from tactile_map.eval.index import COLUMNS, build_index


def _run(root, name, created, reasons, video=False):
    run = root / name
    run.mkdir()
    manifest = {
        "created_utc": created, "gpu": "NVIDIA H200", "slurm_job_id": "42", "scene": "/x/scenes/low_tunnel/scene.yaml",
        "settings": {"stop_force_n": 20.0},
        "reaches": [{"stop_reason": r, "max_force_n": 5.0 + i, "contacts": 3, "unsensed": 0} for i, r in enumerate(reasons)],
        "metrics": {"tactile_occupied_cells": 7, "tactile_free_cells": 100, "tactile_free_false_rate": 0.0},
        "versions": {"tactile_map": {"commit": "0123456789abcdef", "dirty": False}},
    }
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "trajectory.npz").write_bytes(b"x" * 1000)
    if video:
        (run / "probe_1080p60.mp4").write_bytes(b"x" * 2000)
    return run


def test_index_has_one_sorted_row_per_run_and_skips_broken_ones(tmp_path):
    _run(tmp_path, "b_newer", "2026-12-05T00:00:00+00:00", ["completed", "force_limit"], video=True)
    _run(tmp_path, "a_older", "2026-12-04T00:00:00+00:00", ["completed"])
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "manifest.json").write_text("{not json")
    (tmp_path / "no_manifest").mkdir()

    path = build_index(tmp_path)
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == COLUMNS
        rows = list(reader)
    assert [r["run"] for r in rows] == ["a_older", "b_newer"]
    newer = rows[1]
    assert (newer["probes"], newer["completed"], newer["force_limit"]) == ("2", "1", "1")
    assert newer["max_force_n"] == "6.0" and newer["contact_readings"] == "6"
    assert newer["scene"] == "low_tunnel" and newer["commit"] == "0123456789"
    assert newer["has_video"] == "True" and rows[0]["has_video"] == "False"
    assert float(newer["size_mb"]) > 0
    assert not list(tmp_path.glob(".index-*"))   # temporary file replaced atomically
    assert build_index(tmp_path).read_text() == path.read_text()   # rebuilding is idempotent

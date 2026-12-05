"""Visual prior + touch: capture, rgbd2voxel reconstruction, and the unexpected-contact stop (slow; `pytest -m sim`)."""

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.sim

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def visual_occupancy(tmp_path_factory):
    from tactile_map.sim.tunnel import load_static_scene
    from tactile_map.vision.capture import capture_sequence
    from tactile_map.vision.reconstruct import reconstruct
    out = tmp_path_factory.mktemp("vision")
    scene = load_static_scene(ROOT / "scenes" / "low_tunnel")
    capture = capture_sequence(scene, out / "capture")
    looks = [f for f in capture.frames if f["split"] == "integration"]
    assert len(looks) == len(scene.config["trajectory"])
    assert all(0.03 < f["robot_pixel_fraction"] < 0.3 for f in looks), "the robot's arms should occlude part of the view"
    return reconstruct(scene, capture.manifest, out / "reconstruction", out / "run_config.yaml")


def _probe_high(scene_name, occupancy):
    from tactile_map.map import TactileVoxelMap
    from tactile_map.sim.probe_script import DEFAULT_TARGETS, ProbeRecord, ReachLog, run_probe, settle
    from tactile_map.sim.rig import TactileRig
    from tactile_map.sim.tunnel import load_static_scene
    scene = load_static_scene(ROOT / "scenes" / scene_name)
    tmap = TactileVoxelMap.from_occupancy(occupancy)
    assert tmap.spec.matches(scene.grid)
    rig = TactileRig(scene)
    record = ProbeRecord()
    settle(rig, tmap, record, 0.5, ReachLog("settle"))
    assert not record.contact_rows, "resting pose must not touch anything"
    target = next(t for t in DEFAULT_TARGETS if t.name == "right_forward_high")
    return run_probe(rig, tmap, target, record), record


def test_vision_sees_the_probe_path_as_free(visual_occupancy):
    from tactile_map.map import TactileVoxelMap
    from tactile_map.sim.probe_script import DEFAULT_TARGETS
    from wtumi_recon.occupancy import FREE
    tmap = TactileVoxelMap.from_occupancy(visual_occupancy)
    target = next(t for t in DEFAULT_TARGETS if t.name == "right_forward_high")
    states = tmap.state_at(np.linspace(target.pre_w, target.goal_w, 9))
    assert (states == FREE).mean() > 0.8


def test_probe_through_seen_free_space_has_no_unexpected_contact(visual_occupancy):
    log, record = _probe_high("low_tunnel", visual_occupancy)
    assert log.stop_reason == "completed" and log.contacts == 0 and log.unexpected == 0


def test_hidden_glass_triggers_unexpected_contact_and_stop(visual_occupancy):
    log, record = _probe_high("low_tunnel_glass", visual_occupancy)
    assert log.stop_reason == "unexpected_contact" and log.stop_phase == "probe"
    first = record.contact_rows[0]
    assert first[9], "the first contact with the glass is the unexpected one"
    np.testing.assert_allclose(first[3], 0.72, atol=0.01)        # glass front face (y)
    assert first[1].startswith("right_")
    assert log.unsensed == 0

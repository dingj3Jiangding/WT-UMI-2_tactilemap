"""mjlab simulation checks (slow; run with `pytest -m sim`)."""

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.sim

SCENE = Path(__file__).resolve().parents[1] / "scenes" / "low_tunnel"


@pytest.fixture(scope="module")
def setup():
    from tactile_map.map import TactileVoxelMap
    from tactile_map.sim.probe_script import ProbeRecord, ReachLog, settle
    from tactile_map.sim.rig import TactileRig
    from tactile_map.sim.tunnel import load_static_scene
    scene = load_static_scene(SCENE)
    rig = TactileRig(scene)
    tmap = TactileVoxelMap(scene.grid)
    record = ProbeRecord()
    settle(rig, tmap, record, 0.5, ReachLog("settle"))
    return rig, tmap, record


def _probe(setup, name):
    from tactile_map.sim.probe_script import DEFAULT_TARGETS, run_probe
    rig, tmap, record = setup
    target = next(t for t in DEFAULT_TARGETS if t.name == name)
    start = len(record.contact_rows)
    log = run_probe(rig, tmap, target, record)
    return log, record.contact_rows[start:]


def test_kneeling_pose_has_no_unsensed_contact(setup):
    assert setup[0].step().unsensed == []


def test_free_space_probe_has_no_contact_and_reaches_goal(setup):
    log, contacts = _probe(setup, "right_forward_free")
    assert not contacts and log.stop_reason == "completed"
    assert log.final_hand_error_m < 0.02
    assert log.newly_free_cells > 0 and log.unsensed == 0


def test_ceiling_probe_contacts_the_underside_with_a_downward_normal(setup):
    log, contacts = _probe(setup, "left_up_to_low_ceiling")
    assert contacts, "the hand should touch the low ceiling"
    pos = np.array([c[2:5] for c in contacts])
    normal = np.array([c[5:8] for c in contacts])
    np.testing.assert_allclose(pos[:, 2], 0.85, atol=0.01)       # underside of ceiling_low
    assert (pos[:, 1] >= 0.45 - 0.01).all()
    assert (normal[:, 2] < -0.9).all()                           # surface normal faces down, toward the robot
    assert {c[1] for c in contacts} <= {"left_hand_collision", "left_wrist_collision"}
    assert log.max_force_n <= 25 and log.unsensed == 0

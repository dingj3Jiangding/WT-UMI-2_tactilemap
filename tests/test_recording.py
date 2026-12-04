"""CPU checks for the run recording used by the video renderer and viewer replay."""

from types import SimpleNamespace

import numpy as np

from tactile_map.map import ContactEvent, GridSpec
from tactile_map.sim.probe_script import StepChanges
from tactile_map.sim.recording import RunRecorder, Trajectory
from tactile_map.sim.robot import SENSED_GEOMS


def _obs(t, contacts=()):
    return SimpleNamespace(t_s=t, contacts=list(contacts), unsensed=[], link_force_n={g: 0.0 for g in SENSED_GEOMS})


def test_round_trip_and_lookups(tmp_path):
    grid = GridSpec((0, 0, 0), 0.5, 4)
    recorder = RunRecorder(grid, ["probe_a"])
    qpos = iter([np.zeros(3), np.ones(3), 2 * np.ones(3)])
    rig = SimpleNamespace(qpos=lambda: next(qpos))
    recorder.target_index = 0
    recorder.on_step(rig, _obs(0.01), "move", StepChanges(new_free=np.array([[0, 0, 0], [1, 0, 0]])))
    event = ContactEvent(0.02, SENSED_GEOMS[3], np.array([0.6, 0.1, 0.1]), np.array([0, 0, -1.0]), 5.0)
    recorder.on_step(rig, _obs(0.02, [event]), "probe", StepChanges(new_occupied=np.array([[1, 0, 0]])))
    recorder.on_step(rig, _obs(0.03), "retreat", StepChanges())
    recorder.save(tmp_path / "trajectory.npz")

    traj = Trajectory(tmp_path / "trajectory.npz")
    assert traj.duration_s == 0.03 and traj.target_names == ["probe_a"]
    np.testing.assert_allclose(traj.qpos_at(0.015), 0.5 * np.ones(3))
    np.testing.assert_allclose(traj.qpos_at(1.0), 2 * np.ones(3))
    assert traj.step_at(0.0) == 0 and traj.step_at(0.025) == 1
    flat, kind = traj.cells_until(0)
    assert len(flat) == 2 and (kind == 0).all()
    flat, kind = traj.cells_until(1)
    assert len(flat) == 3 and kind[-1] == 1
    pos, normal, force = traj.contacts_at(1)
    np.testing.assert_allclose(pos, [[0.6, 0.1, 0.1]])
    assert force.tolist() == [5.0] and len(traj.contacts_at(2)[0]) == 0
    assert [traj.phase_names[p] for p in traj.data["phase"]] == ["move", "probe", "retreat"]


def test_visible_cells_lets_occupied_win():
    from tactile_map.eval.render import visible_cells
    grid = GridSpec((0, 0, 0), 1.0, 3)
    free, occupied = visible_cells(grid, np.array([0, 1, 1]), np.array([0, 0, 1]))
    np.testing.assert_allclose(free, [[0.5, 0.5, 0.5]])
    np.testing.assert_allclose(occupied, [[0.5, 0.5, 1.5]])

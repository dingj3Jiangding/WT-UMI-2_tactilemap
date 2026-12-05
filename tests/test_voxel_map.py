"""CPU checks for the tactile layer and its compatibility with rgbd2voxel occupancy."""

import numpy as np
import pytest

from wtumi_recon.occupancy import FREE, OCCUPIED, UNKNOWN, EvidenceOccupancyGrid

from tactile_map.map import (RGBD, TACTILE, Capsule, ContactEvent, GridSpec, LinkSweep, TactileVoxelMap,
                             integrate_contact, integrate_sweep)


def _visual_grid():
    # One ray along +z through column (0, 0): cells z=0,1 free, z=2 occupied, z>=3 unknown.
    grid = EvidenceOccupancyGrid([0, 0, 0], 1, 5)
    pose = np.eye(4)
    pose[:3, 3] = (.5, .5, -1)
    grid.integrate([[3.5]], np.eye(3), pose, 10)
    return grid


def _contact(pos, t=0.0, force=5.0, sigma=0.0):
    return ContactEvent(t, "left_hand", np.asarray(pos, float), np.array([0, 0, -1.0]), force, sigma)


def test_index_round_trip_and_outside_points():
    spec = GridSpec((-1, -2, 0.5), 0.25, 8)
    idx = np.array([[0, 0, 0], [7, 3, 5]])
    found, inside = spec.index(spec.center(idx))
    np.testing.assert_array_equal(found, idx)
    assert inside.all()
    _, inside = spec.index([[-1.01, 0, 1], [1.0, -2, 0.5], [np.nan, 0, 0]])
    np.testing.assert_array_equal(inside, [False, False, False])


def test_fused_state_matches_visual_grid_without_tactile_evidence(tmp_path):
    grid = _visual_grid()
    path = tmp_path / "occupancy.npz"
    grid.save(path)
    for tmap in (TactileVoxelMap.from_grid(grid), TactileVoxelMap.from_occupancy(path)):
        np.testing.assert_array_equal(tmap.state, grid.state)
        assert set(np.unique(tmap.source)) <= {0, RGBD}
        assert tmap.summary()["unknown_resolved_by_tactile"] == 0


def test_visual_layer_is_read_only():
    tmap = TactileVoxelMap.from_grid(_visual_grid())
    with pytest.raises(ValueError):
        tmap.visual_hit_count[0, 0, 0] = 1


def test_contact_marks_occupied_with_tactile_source():
    tmap = TactileVoxelMap.empty((0, 0, 0), 1, 5)
    result = integrate_contact(tmap, _contact([3.5, 3.5, 3.5]))
    assert not result.unexpected and result.inside_grid
    np.testing.assert_array_equal(result.new_cells, [[3, 3, 3]])
    assert len(integrate_contact(tmap, _contact([3.5, 3.5, 3.5])).new_cells) == 0
    assert tmap.state_at([3.5, 3.5, 3.5]) == OCCUPIED
    assert tmap.source_at([3.5, 3.5, 3.5]) == TACTILE
    assert tmap.summary()["occupied_tactile_cells"] == 1
    assert tmap.summary()["unknown_resolved_by_tactile"] == 1


def test_contact_sigma_touches_neighbouring_cells():
    tmap = TactileVoxelMap.empty((0, 0, 0), 1, 5)
    result = integrate_contact(tmap, _contact([2.9, 2.5, 2.5], sigma=0.2))
    assert {tuple(c) for c in result.cells} == {(2, 2, 2), (3, 2, 2)}


def test_contact_on_material_where_vision_saw_free_space_is_unexpected_and_wins():
    # Column (0,0): z cells 0,1 free, 2 occupied. A downward-facing surface at z=0.3 (normal -z):
    # the material lies above it, in cells 0 and 1, which vision called free.
    tmap = TactileVoxelMap.from_grid(_visual_grid())
    result = integrate_contact(tmap, _contact([.5, .5, .3]))
    assert result.unexpected
    assert tmap.state_at([.5, .5, .3]) == OCCUPIED
    assert tmap.source_at([.5, .5, .3]) == RGBD | TACTILE
    assert tmap.summary()["tactile_vs_visual_conflict_cells"] == 1


def test_contact_on_a_seen_surface_is_expected_even_from_the_free_cell_in_front():
    # Vision's hit is cell z=2 (surface between z=1.999 and 2). The contact point sits just inside the
    # free cell in front of that surface; behind it (along -normal) lies the occupied cell.
    tmap = TactileVoxelMap.from_grid(_visual_grid())
    assert tmap.state_at([.5, .5, 1.999]) == FREE
    assert not integrate_contact(tmap, _contact([.5, .5, 1.999])).unexpected


def test_contact_in_unknown_or_occupied_space_is_expected():
    tmap = TactileVoxelMap.from_grid(_visual_grid())
    assert not integrate_contact(tmap, _contact([.5, .5, 2.5])).unexpected
    assert not integrate_contact(tmap, _contact([.5, .5, 4.5])).unexpected


def test_contact_without_normal_checks_its_own_cell():
    tmap = TactileVoxelMap.from_grid(_visual_grid())
    event = ContactEvent(0.0, "left_hand", np.array([.5, .5, 1.5]), np.zeros(3), 5.0, 0.0)
    assert integrate_contact(tmap, event).unexpected


def test_contact_outside_grid_is_ignored():
    tmap = TactileVoxelMap.empty((0, 0, 0), 1, 5)
    result = integrate_contact(tmap, _contact([9, 9, 9]))
    assert not result.inside_grid and not len(result.cells)
    assert not tmap.tactile_hit_count.any()


def test_sweep_frees_only_cells_fully_inside_capsule():
    tmap = TactileVoxelMap.empty((0, 0, 0), 0.1, 10)
    capsule = Capsule(np.array([0.2, 0.5, 0.5]), np.array([0.8, 0.5, 0.5]), 0.2)
    newly = integrate_sweep(tmap, LinkSweep(0.0, "left_hand", capsule, contacted=False))
    free = tmap.free_mask()
    assert len(newly) == free.sum() > 0
    assert {tuple(c) for c in newly} == set(map(tuple, np.argwhere(free)))
    corners = (np.stack(np.nonzero(free), axis=1)[:, None, :] +
               np.array(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")).reshape(3, -1).T[None]) * 0.1
    seg = np.clip(corners[..., 0], 0.2, 0.8)
    dist = np.sqrt((corners[..., 0] - seg) ** 2 + (corners[..., 1] - .5) ** 2 + (corners[..., 2] - .5) ** 2)
    assert (dist <= 0.2 + 1e-9).all()
    assert tmap.state_at([0.55, 0.55, 0.55]) == FREE  # cell [0.5,0.6]^3 lies inside the capsule


def test_sweep_with_contact_and_small_capsule_free_nothing():
    tmap = TactileVoxelMap.empty((0, 0, 0), 0.1, 10)
    capsule = Capsule(np.array([0.5, 0.5, 0.5]), np.array([0.5, 0.5, 0.5]), 0.05)
    assert len(integrate_sweep(tmap, LinkSweep(0.0, "l", capsule, contacted=True))) == 0
    assert len(integrate_sweep(tmap, LinkSweep(0.0, "l", capsule, contacted=False))) == 0
    assert not tmap.tactile_free_count.any()


def test_sweep_coverage_accumulates_across_instants():
    tmap = TactileVoxelMap.empty((0, 0, 0), 0.1, 10)
    # A small sphere (radius 0.06) moving through the cell [0.4,0.5]^3 covers it only in union.
    target = (4, 4, 4)
    for x in np.linspace(0.38, 0.52, 15):
        for y in (0.4, 0.45, 0.5):
            for z in (0.4, 0.45, 0.5):
                p = np.array([x, y, z])
                integrate_sweep(tmap, LinkSweep(0.0, "l", Capsule(p, p, 0.06), contacted=False))
    assert tmap.tactile_free_count[target] == 1


def test_tactile_free_never_overrides_occupied():
    tmap = TactileVoxelMap.from_grid(_visual_grid())
    capsule = Capsule(np.array([0.5, 0.5, 2.5]), np.array([0.5, 0.5, 2.5]), 1.0)
    integrate_sweep(tmap, LinkSweep(0.0, "l", capsule, contacted=False))
    assert tmap.tactile_free_count[0, 0, 2] == 1
    assert tmap.state[0, 0, 2] == OCCUPIED
    assert tmap.summary()["tactile_vs_visual_conflict_cells"] == 1


def test_distance_to_occupied_is_euclidean_and_updates():
    tmap = TactileVoxelMap.empty((0, 0, 0), 0.5, 8)
    assert np.isinf(tmap.distance_to_occupied([[1, 1, 1]])).all()
    integrate_contact(tmap, _contact([0.25, 0.25, 0.25]))
    d = tmap.distance_to_occupied([[0.25, 0.25, 0.25], [1.75, 0.25, 0.25], [1.25, 1.25, 0.25], [9, 9, 9]])
    np.testing.assert_allclose(d[:3], [0, 1.5, np.sqrt(2)])
    assert np.isnan(d[3])


def test_local_crop_pads_outside_with_unknown():
    tmap = TactileVoxelMap.empty((0, 0, 0), 1, 5)
    integrate_contact(tmap, _contact([0.5, 0.5, 0.5]))
    state, source = tmap.local_crop([0.5, 0.5, 0.5], 1)
    assert state.shape == (3, 3, 3)
    assert state[1, 1, 1] == OCCUPIED and source[1, 1, 1] == TACTILE
    assert (state[0] == UNKNOWN).all() and (source[0] == 0).all()


def test_tactile_layer_round_trip_and_grid_check(tmp_path):
    tmap = TactileVoxelMap.from_grid(_visual_grid())
    integrate_contact(tmap, _contact([2.5, 2.5, 2.5], t=1.5, force=7.0))
    integrate_sweep(tmap, LinkSweep(0.0, "l", Capsule(np.array([3.5, 3.5, .5]), np.array([3.5, 3.5, 1.5]), 1.0), False))
    path = tmp_path / "tactile_layer.npz"
    tmap.save_tactile(path)
    loaded = TactileVoxelMap.from_grid(_visual_grid()).load_tactile(path)
    np.testing.assert_array_equal(loaded.state, tmap.state)
    np.testing.assert_array_equal(loaded.source, tmap.source)
    assert loaded.contacts == tmap.contacts
    with pytest.raises(ValueError, match="grid does not match"):
        TactileVoxelMap.empty((0, 0, 0), 0.5, 5).load_tactile(path)

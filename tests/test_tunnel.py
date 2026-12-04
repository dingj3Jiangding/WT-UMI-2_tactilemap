"""CPU checks for scene loading and ground truth."""

from pathlib import Path

import numpy as np
import pytest

from tactile_map.map import GridSpec
from tactile_map.sim.tunnel import Box, distance_to_boxes, environment_spec, load_static_scene, occupied_ground_truth

SCENE = Path(__file__).resolve().parents[1] / "scenes" / "low_tunnel"


def test_low_tunnel_loads_with_rgbd2voxel_schema_and_grid():
    scene = load_static_scene(SCENE)
    assert {b.name for b in scene.boxes} == {"floor", "left_wall", "right_wall", "ceiling_high", "ceiling_low", "block"}
    assert scene.grid.resolution == 128
    assert scene.grid.voxel_size_m == pytest.approx(3.2 / 128)


def test_environment_geoms_are_group_zero_and_collide():
    scene = load_static_scene(SCENE)
    model = environment_spec(scene.boxes).compile()
    assert model.ngeom == len(scene.boxes)
    assert (model.geom_group == 0).all()
    assert (model.geom_contype == 1).all() and (model.geom_conaffinity == 1).all()
    floor = model.geom("floor")
    np.testing.assert_allclose(model.geom_size[floor.id], [1.0, 2.0, 0.05])


def test_ground_truth_counts_partial_overlap_only_with_positive_measure():
    grid = GridSpec((0, 0, 0), 1.0, 4)
    truth = occupied_ground_truth(grid, [Box("b", (1.5, 1.5, 1.0), (1.0, 1.0, 1.0), (1, 1, 1, 1))])
    # x,y in [1,2] -> cell 1; z in [0.5,1.5] -> cells 0 and 1. Touching faces do not count.
    assert set(map(tuple, np.argwhere(truth))) == {(1, 1, 0), (1, 1, 1)}


def test_distance_to_boxes():
    box = Box("b", (0, 0, 0), (2, 2, 2), (1, 1, 1, 1))
    np.testing.assert_allclose(distance_to_boxes([[0, 0, 0], [2, 0, 0], [2, 2, 1]], [box]), [0, 1, np.sqrt(2)])

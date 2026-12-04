"""Compare tactile evidence with the scene's ground-truth boxes."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..map.voxel_map import TactileVoxelMap
from ..sim.tunnel import distance_to_boxes, occupied_ground_truth


def tactile_metrics(tmap: TactileVoxelMap, boxes, contact_points=None) -> dict:
    truth = occupied_ground_truth(tmap.spec, boxes)
    near_truth = ndimage.binary_dilation(truth, structure=np.ones((3, 3, 3), dtype=bool))
    tactile_occ = tmap.tactile_hit_count > 0
    tactile_free = tmap.tactile_free_count > 0
    n_occ, n_free = int(tactile_occ.sum()), int(tactile_free.sum())
    result = {
        "tactile_occupied_cells": n_occ,
        "tactile_occupied_within_one_cell_of_truth": (float((tactile_occ & near_truth).sum() / n_occ) if n_occ else None),
        "tactile_occupied_overlapping_truth": (float((tactile_occ & truth).sum() / n_occ) if n_occ else None),
        "tactile_free_cells": n_free,
        "tactile_free_inside_truth": int((tactile_free & truth).sum()),
        "tactile_free_false_rate": (float((tactile_free & truth).sum() / n_free) if n_free else None),
        "unknown_resolved_by_tactile": tmap.summary()["unknown_resolved_by_tactile"],
    }
    if contact_points is not None and len(contact_points):
        distance = distance_to_boxes(contact_points, boxes)
        result.update(contact_points=int(len(distance)), contact_distance_mean_m=float(distance.mean()),
                      contact_distance_max_m=float(distance.max()))
    return result

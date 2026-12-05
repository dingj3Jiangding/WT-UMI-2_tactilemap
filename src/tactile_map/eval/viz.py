"""Orthographic projections of the tactile map over the ground-truth geometry, and PLY export."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from ..map.voxel_map import TactileVoxelMap  # noqa: E402
from ..sim.tunnel import occupied_ground_truth  # noqa: E402

# 0 nothing, 1 ground truth only, 2 tactile free, 3 tactile occupied
_COLORS = ListedColormap(["#ffffff", "#d9dce1", "#4caf7d", "#d1495b"])
_VIEWS = (("Top (x-y)", 2, (0, 1)), ("Side (y-z)", 0, (1, 2)), ("Front (x-z)", 1, (0, 2)))


def _projection(truth, free, occupied, axis):
    image = np.zeros(np.delete(truth.shape, axis), dtype=np.uint8)
    image[truth.any(axis=axis)] = 1
    image[free.any(axis=axis)] = 2
    image[occupied.any(axis=axis)] = 3
    return image


def save_projections(tmap: TactileVoxelMap, boxes, path, contact_points=None, crop_margin_cells: int = 6,
                     title: str = "Tactile evidence", unexpected_points=None):
    spec = tmap.spec
    truth = occupied_ground_truth(spec, boxes)
    free, occupied = tmap.tactile_free_count > 0, tmap.tactile_hit_count > 0
    evidence = free | occupied
    if evidence.any():
        idx = np.argwhere(evidence)
        lo = np.maximum(idx.min(axis=0) - crop_margin_cells, 0)
        hi = np.minimum(idx.max(axis=0) + crop_margin_cells + 1, spec.resolution)
    else:
        lo, hi = np.zeros(3, int), np.full(3, spec.resolution)
    window = tuple(slice(a, b) for a, b in zip(lo, hi))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    names = "xyz"
    for ax, (label, axis, (u, v)) in zip(axes, _VIEWS):
        image = _projection(truth[window], free[window], occupied[window], axis)
        extent = [spec.origin[u] + lo[u] * spec.voxel_size_m, spec.origin[u] + hi[u] * spec.voxel_size_m,
                  spec.origin[v] + lo[v] * spec.voxel_size_m, spec.origin[v] + hi[v] * spec.voxel_size_m]
        ax.imshow(image.T, origin="lower", extent=extent, cmap=_COLORS, vmin=0, vmax=3, interpolation="nearest")
        if contact_points is not None and len(contact_points):
            ax.scatter(contact_points[:, u], contact_points[:, v], s=10, c="black", marker="x", linewidths=0.8)
        if unexpected_points is not None and len(unexpected_points):
            ax.scatter(unexpected_points[:, u], unexpected_points[:, v], s=160, facecolors="none", edgecolors="#7b2cbf",
                       linewidths=2.0)
        ax.set_title(label)
        ax.set_xlabel(f"{names[u]} (m)")
        ax.set_ylabel(f"{names[v]} (m)")
        ax.set_aspect("equal")
    handles = [plt.Rectangle((0, 0), 1, 1, color=_COLORS(i)) for i in (1, 2, 3)]
    handles.append(plt.Line2D([], [], color="black", marker="x", linestyle=""))
    handles.append(plt.Line2D([], [], color="#7b2cbf", marker="o", markerfacecolor="none", linestyle="", markersize=10))
    fig.legend(handles, ["ground truth (projected)", "tactile free", "tactile occupied", "contact point",
                         "unexpected contact"], loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"{title}  -  {spec.voxel_size_m * 100:.1f} cm cells, projections take any cell along the view axis")
    fig.savefig(Path(path), dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_ply(tmap: TactileVoxelMap, path):
    """Cell centres of tactile evidence as a coloured ASCII point cloud (green free, red occupied)."""
    free = np.argwhere((tmap.tactile_free_count > 0) & (tmap.tactile_hit_count == 0))
    occupied = np.argwhere(tmap.tactile_hit_count > 0)
    points = np.concatenate([tmap.spec.center(free), tmap.spec.center(occupied)])
    colors = np.concatenate([np.tile([76, 175, 125], (len(free), 1)), np.tile([209, 73, 91], (len(occupied), 1))])
    with open(Path(path), "w", encoding="ascii") as handle:
        handle.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n"
                     "property float x\nproperty float y\nproperty float z\n"
                     "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(points, colors):
            handle.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")

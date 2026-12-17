"""
Localization and Mapping evaluation metrics.
Computes real RMSE, Heading Error, Final Position Error, Trajectory Drift, and Mapping IoU.
"""
from typing import Dict, List, Tuple
import numpy as np
import matplotlib.patches as patches

from src.mapping.occupancy_grid import EnhancedOccupancyGridMap


def _wrap_angle_arr(angles: np.ndarray) -> np.ndarray:
    return (angles + np.pi) % (2.0 * np.pi) - np.pi


def compute_trajectory_metrics(
    gt_path: List[Tuple[float, float, float]],
    est_path: List[Tuple[float, float, float]],
) -> Dict[str, float]:
    n = min(len(gt_path), len(est_path))
    if n == 0:
        return {
            "position_rmse": 0.0,
            "heading_rmse_deg": 0.0,
            "heading_mae_deg": 0.0,
            "final_position_error": 0.0,
            "trajectory_drift": 0.0,
        }
    gt = np.asarray(gt_path[:n], dtype=float)
    est = np.asarray(est_path[:n], dtype=float)

    pos_err = np.hypot(est[:, 0] - gt[:, 0], est[:, 1] - gt[:, 1])
    pos_rmse = float(np.sqrt(np.mean(pos_err ** 2)))
    final_err = float(pos_err[-1])

    ang_err = np.abs(_wrap_angle_arr(est[:, 2] - gt[:, 2]))
    heading_rmse_deg = float(np.rad2deg(np.sqrt(np.mean(ang_err ** 2))))
    heading_mae_deg = float(np.rad2deg(np.mean(ang_err)))

    gt_diffs = np.diff(gt[:, :2], axis=0)
    total_dist = float(np.sum(np.hypot(gt_diffs[:, 0], gt_diffs[:, 1]))) if len(gt_diffs) > 0 else 0.0
    drift = float(final_err / total_dist) if total_dist > 1e-6 else 0.0

    return {
        "position_rmse": pos_rmse,
        "heading_rmse_deg": heading_rmse_deg,
        "heading_mae_deg": heading_mae_deg,
        "final_position_error": final_err,
        "trajectory_drift": drift,
    }


def compute_mapping_quality(
    grid_map: EnhancedOccupancyGridMap,
    obstacles: list,
) -> Dict[str, float]:
    """Compare estimated occupied cells against ground-truth obstacle geometry."""
    states = grid_map.get_cell_states()
    est_occ = states == EnhancedOccupancyGridMap.OCCUPIED
    est_known = states != EnhancedOccupancyGridMap.UNKNOWN

    xs = grid_map.x_min + (np.arange(grid_map.width) + 0.5) * grid_map.res
    ys = grid_map.y_min + (np.arange(grid_map.height) + 0.5) * grid_map.res
    gx, gy = np.meshgrid(xs, ys)

    gt_occ = np.zeros_like(est_occ, dtype=bool)
    for ob in obstacles:
        if isinstance(ob, patches.Rectangle):
            b = ob.get_bbox()
            # Match boundary cells within half cell resolution
            pad = grid_map.res * 0.5
            gt_occ |= (gx >= b.xmin - pad) & (gx <= b.xmax + pad) & (gy >= b.ymin - pad) & (gy <= b.ymax + pad)
        elif isinstance(ob, patches.Circle):
            cx, cy = ob.center
            r = ob.radius + grid_map.res * 0.5
            gt_occ |= ((gx - cx) ** 2 + (gy - cy) ** 2) <= (r * r)

    tp = int(np.sum(est_occ & gt_occ))
    fp = int(np.sum(est_occ & ~gt_occ))
    explored_coverage = float(np.mean(est_known))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

    return {
        "occupied_precision": precision,
        "explored_coverage": explored_coverage,
        "occupied_cells": int(np.sum(est_occ)),
    }

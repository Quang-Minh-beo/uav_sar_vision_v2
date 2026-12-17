"""
Enhanced Occupancy Grid Map inheriting teacher's OccupancyGridMap (V4).
Adds grid_to_world, save_to_npz, cell state classification (Unknown/Free/Occupied),
and obstacle inflation where Unknown is NEVER treated as Free by default.
"""
from typing import Tuple
import numpy as np

from src.teacher_base.OccupancyGrid import OccupancyGridMap


class EnhancedOccupancyGridMap(OccupancyGridMap):
    """Extends teacher's OccupancyGridMap with safe planning helpers & NPZ export."""

    UNKNOWN = -1
    FREE = 0
    OCCUPIED = 1

    def __init__(
        self,
        x_min: float = -20.0,
        x_max: float = 20.0,
        y_min: float = -20.0,
        y_max: float = 20.0,
        resolution: float = 0.2,
        wall_mode: str = "soft",
    ):
        super().__init__(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, resolution=resolution)
        self.set_wall_mode(wall_mode)

    def grid_to_world(self, row: int, col: int) -> Tuple[float, float]:
        x = self.x_min + (col + 0.5) * self.res
        y = self.y_min + (row + 0.5) * self.res
        return float(x), float(y)

    def get_cell_states(self, occ_thresh: float = 0.65, free_thresh: float = 0.35) -> np.ndarray:
        """
        Classify grid into:
        -1 (UNKNOWN), 0 (FREE), 1 (OCCUPIED)
        """
        prob = self.get_probability_map()
        states = np.full(prob.shape, self.UNKNOWN, dtype=np.int8)
        states[prob <= free_thresh] = self.FREE
        states[prob >= occ_thresh] = self.OCCUPIED
        return states

    def get_occupied_points(
        self,
        log_odds_thresh: float = 1.0,
        fallback_thresh: float = 0.5,
    ) -> np.ndarray:
        rows, cols = np.where(self.log_odds > log_odds_thresh)
        if rows.size == 0 and fallback_thresh is not None:
            rows, cols = np.where(self.log_odds > fallback_thresh)
        if rows.size == 0:
            return np.empty((0, 2), dtype=float)
        ox = self.x_min + (cols + 0.5) * self.res
        oy = self.y_min + (rows + 0.5) * self.res
        return np.column_stack((ox, oy))

    def get_inflated_obstacle_mask(
        self,
        inflation_radius: float,
        treat_unknown_as_occupied: bool = True,
        occ_log_odds_thresh: float = 0.6,
        unknown_abs_tol: float = 0.15,
    ) -> np.ndarray:
        """
        Return boolean mask (height, width) where True = impassable.
        By default, Unknown cells are NOT treated as Free for safety.
        """
        occ = self.log_odds >= occ_log_odds_thresh
        if treat_unknown_as_occupied:
            unknown = np.abs(self.log_odds) <= unknown_abs_tol
            base = occ | unknown
        else:
            base = occ

        cells = int(np.ceil(float(inflation_radius) / self.res))
        if cells <= 0:
            return base

        # Inflate only occupied cells (not unknown cells) to avoid closing narrow frontiers,
        # OR inflate occupied cells while keeping unknown cells impassable.
        inflated = base.copy()
        occ_rows, occ_cols = np.where(occ)
        if occ_rows.size == 0:
            return inflated

        offsets = []
        for dr in range(-cells, cells + 1):
            for dc in range(-cells, cells + 1):
                if dr * dr + dc * dc <= cells * cells:
                    offsets.append((dr, dc))

        h, w = self.height, self.width
        for dr, dc in offsets:
            r_src_start = max(0, -dr)
            r_src_end = min(h, h - dr)
            c_src_start = max(0, -dc)
            c_src_end = min(w, w - dc)
            r_dst_start = max(0, dr)
            r_dst_end = min(h, h + dr)
            c_dst_start = max(0, dc)
            c_dst_end = min(w, w + dc)
            inflated[r_dst_start:r_dst_end, c_dst_start:c_dst_end] |= occ[
                r_src_start:r_src_end, c_src_start:c_src_end
            ]
        return inflated

    def save_to_npz(self, filepath: str) -> None:
        np.savez(
            filepath,
            grid=self.get_probability_map(),
            resolution=self.res,
            bounds=np.array([self.x_min, self.x_max, self.y_min, self.y_max], dtype=float),
        )

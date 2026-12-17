"""
Point Cloud Mapping (BTH4 heritage).
Accumulates LiDAR hit points in world coordinates with voxel deduplication and range filtering.
"""
from typing import Optional
import numpy as np


class PointCloudMap:
    """Voxel-filtered 2D point cloud map."""

    def __init__(self, voxel_size: float = 0.15, max_points: int = 20000):
        self.voxel_size = float(voxel_size)
        self.max_points = int(max_points)
        self._voxels = {}  # (vx, vy) -> np.ndarray([x, y])
        self._points_cache: Optional[np.ndarray] = None

    def add_scan_world(
        self,
        hit_points_world: np.ndarray,
        robot_pose: Optional[tuple] = None,
        min_range: float = 0.15,
        max_range: float = 12.0,
    ) -> None:
        if hit_points_world is None or len(hit_points_world) == 0:
            return
        pts = np.asarray(hit_points_world, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2:
            return

        if robot_pose is not None:
            rx, ry = float(robot_pose[0]), float(robot_pose[1])
            d = np.hypot(pts[:, 0] - rx, pts[:, 1] - ry)
            pts = pts[(d >= min_range) & (d <= max_range)]
            if len(pts) == 0:
                return

        inv_v = 1.0 / self.voxel_size
        changed = False
        for px, py in pts:
            key = (int(np.floor(px * inv_v)), int(np.floor(py * inv_v)))
            if key not in self._voxels:
                self._voxels[key] = np.array([px, py], dtype=float)
                changed = True

        # Enforce capacity limit by keeping most recent voxels
        if len(self._voxels) > self.max_points:
            excess = len(self._voxels) - self.max_points
            for k in list(self._voxels.keys())[:excess]:
                del self._voxels[k]
            changed = True

        if changed:
            self._points_cache = None

    def get_points(self) -> np.ndarray:
        if self._points_cache is None:
            if not self._voxels:
                self._points_cache = np.empty((0, 2), dtype=float)
            else:
                self._points_cache = np.array(list(self._voxels.values()), dtype=float)
        return self._points_cache

    def __len__(self) -> int:
        return len(self._voxels)

    def reset(self) -> None:
        self._voxels.clear()
        self._points_cache = None

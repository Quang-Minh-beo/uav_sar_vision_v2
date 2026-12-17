"""
SLAM Pipeline integrating Odometry -> EKF Prediction -> ICP Scan-to-Map ->
EKF Update -> Estimated Pose -> OccupancyGridMap + PointCloudMap.
Ground Truth is strictly isolated for evaluation only (never used for mapping in SLAM mode).
"""
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.interfaces.sensor_interface import SimulatedLidarAdapter
from src.localization.odometry import OdometryTracker
from src.localization.icp_localizer import EnhancedICPLocalizer, ICPResult
from src.mapping.occupancy_grid import EnhancedOccupancyGridMap
from src.mapping.point_cloud_map import PointCloudMap


class SLAMPipeline:
    """Coordinated Localization & Mapping pipeline."""

    VALID_MODES = ("slam", "mapping_gt", "localization", "odom_only")

    def __init__(
        self,
        grid_map: EnhancedOccupancyGridMap,
        point_cloud: PointCloudMap,
        localizer: EnhancedICPLocalizer,
        odom_tracker: OdometryTracker,
        mode: str = "slam",
        lidar_max_range: float = 12.0,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid mode {mode}, expected one of {self.VALID_MODES}")
        self.grid_map = grid_map
        self.point_cloud = point_cloud
        self.localizer = localizer
        self.odom_tracker = odom_tracker
        self.mode = mode
        self.lidar_max_range = float(lidar_max_range)

        # Trajectory histories for evaluation & visualization
        self.gt_path: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
        self.odom_path: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
        self.icp_path: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
        self.ekf_icp_path: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
        self.icp_errors: List[float] = []

    def set_mode(self, mode: str) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid mode {mode}, expected one of {self.VALID_MODES}")
        self.mode = mode

    def reset(self, initial_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0), reset_maps: bool = True) -> None:
        self.localizer.reset(initial_pose=initial_pose)
        self.odom_tracker.reset(*initial_pose)
        if reset_maps:
            self.grid_map.reset()
            self.point_cloud.reset()
        self.gt_path = [initial_pose]
        self.odom_path = [initial_pose]
        self.icp_path = [initial_pose]
        self.ekf_icp_path = [initial_pose]
        self.icp_errors.clear()

    def step(
        self,
        gt_pose: Tuple[float, float, float],
        odom_increment: Tuple[float, float, float],
        scan_ego_hits: np.ndarray,
        scan_ego_free: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Execute one SLAM/Mapping step.
        Note: gt_pose is ONLY used for:
          1) recording gt_path for evaluation metrics, and
          2) mapping_gt mode (explicit Ground-Truth Mapping mode).
        In slam, localization, and odom_only modes, gt_pose is NEVER used for localization or mapping.
        """
        dx, dy, dtheta = odom_increment

        # 1. Odometry Dead-Reckoning
        odom_pose = self.odom_tracker.apply_increment(dx, dy, dtheta)

        # 2. EKF Prediction
        self.localizer.predict(dx, dy, dtheta)

        # 3. Extract local map points for Scan-to-Map ICP
        est_x, est_y, est_th = self.localizer.get_pose()
        map_points = self.grid_map.get_occupied_points(log_odds_thresh=1.5, fallback_thresh=0.5)
        if len(map_points) > 0:
            d2 = (map_points[:, 0] - est_x) ** 2 + (map_points[:, 1] - est_y) ** 2
            local_map_pts = map_points[d2 <= (self.lidar_max_range + 4.0) ** 2]
        else:
            local_map_pts = np.empty((0, 2), dtype=float)

        # 4. ICP Scan-to-Map + EKF Update
        icp_res: ICPResult = self.localizer.match_scan_to_map(scan_ego_hits, local_map_pts)
        if icp_res.success and np.isfinite(icp_res.mean_error):
            self.icp_errors.append(icp_res.mean_error)

        ekf_pose = self.localizer.get_pose()
        icp_only_pose = self.localizer.get_icp_only_pose()

        # 5. Select active pose according to mode (NO GT leakage in slam/localization/odom_only)
        if self.mode == "mapping_gt":
            active_pose = gt_pose
        elif self.mode == "odom_only":
            active_pose = odom_pose
        else:  # "slam" or "localization"
            active_pose = ekf_pose

        # 6. Update maps (unless in localization-only mode)
        hits_world = SimulatedLidarAdapter.ego_to_world(scan_ego_hits, *active_pose)
        free_world = (
            SimulatedLidarAdapter.ego_to_world(scan_ego_free, *active_pose)
            if scan_ego_free is not None and len(scan_ego_free) > 0
            else np.empty((0, 2), dtype=float)
        )

        if self.mode != "localization":
            self.grid_map.update(active_pose[0], active_pose[1], hits_world, free_world)
            self.point_cloud.add_scan_world(
                hits_world, robot_pose=active_pose, max_range=self.lidar_max_range
            )

        # 7. Record paths
        self.gt_path.append(gt_pose)
        self.odom_path.append(odom_pose)
        self.icp_path.append(icp_only_pose)
        self.ekf_icp_path.append(ekf_pose)

        return {
            "active_pose": active_pose,
            "gt_pose": gt_pose,
            "odom_pose": odom_pose,
            "icp_only_pose": icp_only_pose,
            "ekf_pose": ekf_pose,
            "icp_result": icp_res,
            "hits_world": hits_world,
        }

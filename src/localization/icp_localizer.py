"""
Enhanced ICP Localizer inheriting teacher's icp() & ICP_Localizer (src/teacher_base/ICP.py).
Supports both Scan-to-Map and Scan-to-Scan matching with quality gating,
outlier rejection, and standalone ICP-only pose tracking for comparison.
"""
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from src.teacher_base.ICP import icp
from src.localization.ekf_localizer import EnhancedEKFLocalizer


@dataclass
class ICPResult:
    success: bool
    pose: Tuple[float, float, float]
    mean_error: float
    inlier_ratio: float
    num_valid: int
    trans_jump: float
    rot_jump: float
    reason: str = "ok"


class EnhancedICPLocalizer:
    """
    Wraps teacher's icp() and EnhancedEKFLocalizer.
    Provides:
    - match_scan_to_map(): Scan-to-Map ICP + EKF fusion
    - match_scan_to_scan(): Scan-to-Scan ICP (BTH4 heritage)
    - Standalone ICP-only pose tracker (no EKF) for comparison
    """

    def __init__(
        self,
        initial_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        ekf: Optional[EnhancedEKFLocalizer] = None,
        max_iterations: int = 20,
        tolerance: float = 1e-4,
        distance_threshold: float = 0.8,
        min_inliers: int = 15,
        min_inlier_ratio: float = 0.35,
        max_mean_error: float = 0.25,
        max_trans_jump: float = 0.35,
        max_rot_jump_deg: float = 12.0,
    ):
        self.ekf = ekf if ekf is not None else EnhancedEKFLocalizer(initial_pose=initial_pose)
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)
        self.distance_threshold = float(distance_threshold)
        self.min_inliers = int(min_inliers)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.max_mean_error = float(max_mean_error)
        self.max_trans_jump = float(max_trans_jump)
        self.max_rot_jump = float(np.deg2rad(max_rot_jump_deg))

        # Standalone ICP-only pose (predicted with odom, updated directly by ICP)
        self.icp_only_pose = np.array(initial_pose, dtype=float)
        self.last_result: Optional[ICPResult] = None

    def reset(self, initial_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        self.ekf.reset(initial_pose=initial_pose)
        self.icp_only_pose = np.array(initial_pose, dtype=float)
        self.last_result = None

    def predict(self, dx: float, dy: float, dtheta: float) -> None:
        self.ekf.predict(dx, dy, dtheta)
        # Propagate ICP-only pose with odometry increment as initial guess
        x, y, th = self.icp_only_pose
        c, s = np.cos(th), np.sin(th)
        self.icp_only_pose[0] = x + dx * c - dy * s
        self.icp_only_pose[1] = y + dx * s + dy * c
        self.icp_only_pose[2] = float((th + dtheta + np.pi) % (2.0 * np.pi) - np.pi)

    def _run_icp_against_target(
        self,
        scan_ego: np.ndarray,
        target_points: np.ndarray,
        prior_pose: Tuple[float, float, float],
        distance_threshold: Optional[float] = None,
    ) -> ICPResult:
        if scan_ego is None or target_points is None:
            return ICPResult(False, prior_pose, float("inf"), 0.0, 0, 0.0, 0.0, "empty_input")
        if len(scan_ego) < self.min_inliers or len(target_points) < self.min_inliers:
            return ICPResult(False, prior_pose, float("inf"), 0.0, 0, 0.0, 0.0, "insufficient_points")

        dist_th = self.distance_threshold if distance_threshold is None else float(distance_threshold)
        x_est, y_est, theta_est = prior_pose
        c, s = np.cos(theta_est), np.sin(theta_est)
        R_est = np.array([[c, -s], [s, c]])
        p_est = np.array([x_est, y_est])

        scan_world = (R_est @ scan_ego.T).T + p_est
        R_icp, t_icp, mean_err, inlier_ratio, num_valid = icp(
            scan_world,
            target_points,
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
            distance_threshold=dist_th,
        )

        if num_valid < self.min_inliers or inlier_ratio < self.min_inlier_ratio:
            return ICPResult(False, prior_pose, mean_err, inlier_ratio, num_valid, 0.0, 0.0, "low_inliers")
        if mean_err > self.max_mean_error:
            return ICPResult(False, prior_pose, mean_err, inlier_ratio, num_valid, 0.0, 0.0, "high_error")

        p_meas = R_icp @ p_est + t_icp
        delta_theta = float(np.arctan2(R_icp[1, 0], R_icp[0, 0]))
        trans_jump = float(np.hypot(p_meas[0] - x_est, p_meas[1] - y_est))

        if trans_jump > self.max_trans_jump or abs(delta_theta) > self.max_rot_jump:
            return ICPResult(
                False, prior_pose, mean_err, inlier_ratio, num_valid,
                trans_jump, abs(delta_theta), "jump_rejected",
            )

        z_theta = float((theta_est + delta_theta + np.pi) % (2.0 * np.pi) - np.pi)
        meas_pose = (float(p_meas[0]), float(p_meas[1]), z_theta)
        return ICPResult(
            True, meas_pose, mean_err, inlier_ratio, num_valid,
            trans_jump, abs(delta_theta), "ok",
        )

    def match_scan_to_map(
        self,
        scan_ego: np.ndarray,
        map_points: np.ndarray,
        distance_threshold: Optional[float] = None,
    ) -> ICPResult:
        """Run Scan-to-Map ICP for both EKF+ICP and standalone ICP-only comparison."""
        # 1. EKF + ICP
        ekf_prior = self.ekf.get_pose()
        res = self._run_icp_against_target(scan_ego, map_points, ekf_prior, distance_threshold)
        if res.success:
            error_scale = (res.mean_error / 0.05) ** 2
            accepted, d2 = self.ekf.update_gated(
                res.pose[0], res.pose[1], res.pose[2], error_scale=error_scale
            )
            if not accepted:
                res = ICPResult(
                    False, self.ekf.get_pose(), res.mean_error, res.inlier_ratio,
                    res.num_valid, res.trans_jump, res.rot_jump, f"ekf_mahalanobis_rejected({d2:.2f})",
                )
            else:
                res = ICPResult(
                    True, self.ekf.get_pose(), res.mean_error, res.inlier_ratio,
                    res.num_valid, res.trans_jump, res.rot_jump, "ok",
                )

        # 2. Standalone ICP-only update (no EKF)
        icp_prior = (float(self.icp_only_pose[0]), float(self.icp_only_pose[1]), float(self.icp_only_pose[2]))
        res_only = self._run_icp_against_target(scan_ego, map_points, icp_prior, distance_threshold)
        if res_only.success:
            self.icp_only_pose[:] = res_only.pose

        self.last_result = res
        return res

    def match_scan_to_scan(
        self,
        scan_ego_curr: np.ndarray,
        scan_world_prev: np.ndarray,
        prior_pose: Tuple[float, float, float],
        distance_threshold: Optional[float] = None,
    ) -> ICPResult:
        """Run Scan-to-Scan ICP (BTH4 heritage)."""
        return self._run_icp_against_target(scan_ego_curr, scan_world_prev, prior_pose, distance_threshold)

    def get_pose(self) -> Tuple[float, float, float]:
        return self.ekf.get_pose()

    def get_icp_only_pose(self) -> Tuple[float, float, float]:
        return float(self.icp_only_pose[0]), float(self.icp_only_pose[1]), float(self.icp_only_pose[2])

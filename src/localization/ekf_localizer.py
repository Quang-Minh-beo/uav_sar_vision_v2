"""
Enhanced EKF Localizer inheriting teacher's EKF_Pose (src/teacher_base/Kalman.py).
Upgrades:
- Explicit innovation & innovation covariance S
- Mahalanobis distance gating (outlier rejection)
- Covariance symmetry and PSD enforcement
"""
from typing import Tuple
import numpy as np

from src.teacher_base.Kalman import EKF_Pose


class EnhancedEKFLocalizer(EKF_Pose):
    """EKF for 2D robot pose [x, y, theta]^T with Mahalanobis gating."""

    def __init__(
        self,
        initial_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        q_xy: float = 0.03,
        q_theta_deg: float = 4.0,
        r_xy: float = 0.03,
        r_theta_deg: float = 0.8,
        mahalanobis_threshold: float = 9.21,  # chi2(df=3, p=0.99)
    ):
        super().__init__(initial_pose=initial_pose)
        self.q_xy = float(q_xy)
        self.q_theta = float(np.deg2rad(q_theta_deg))
        self.R_base = np.diag([r_xy ** 2, r_xy ** 2, np.deg2rad(r_theta_deg) ** 2])
        self.mahalanobis_threshold = float(mahalanobis_threshold)
        self.last_mahalanobis_d2 = 0.0
        self.accepted_updates = 0
        self.rejected_updates = 0

    def reset(self, initial_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        super().reset(initial_pose=initial_pose)
        self.last_mahalanobis_d2 = 0.0
        self.accepted_updates = 0
        self.rejected_updates = 0

    def update_gated(
        self,
        z_x: float,
        z_y: float,
        z_theta: float,
        error_scale: float = 1.0,
    ) -> Tuple[bool, float]:
        """
        Update EKF state with Mahalanobis gating.
        Returns (accepted, mahalanobis_d2).
        """
        z = np.array([z_x, z_y, z_theta], dtype=float)
        y_innov = z - self.state
        y_innov[2] = self._wrap_angle(y_innov[2])

        R = self.R_base * max(1.0, float(error_scale))
        S = self.P + R
        S = 0.5 * (S + S.T)
        S_inv = np.linalg.inv(S)

        d2 = float(y_innov.T @ S_inv @ y_innov)
        self.last_mahalanobis_d2 = d2

        if d2 > self.mahalanobis_threshold:
            self.rejected_updates += 1
            return False, d2

        K = self.P @ S_inv
        self.state = self.state + K @ y_innov
        self.state[2] = self._wrap_angle(self.state[2])

        I_KH = np.eye(3) - K
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        # Enforce symmetry and minimum diagonal floor for numerical stability
        self.P = 0.5 * (self.P + self.P.T)
        np.fill_diagonal(self.P, np.maximum(np.diag(self.P), 1e-8))
        self.accepted_updates += 1
        return True, d2

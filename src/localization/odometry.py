"""
Odometry Tracker inheriting teacher's Odometry.py (BTH5) and
Differential_Robot.get_odometry_increment() (GridMap V4).
Tracks dead-reckoning pose and trajectory history with simulated slip noise.
"""
from typing import List, Tuple
import numpy as np

from src.teacher_base.Odometry import Odometry


class OdometryTracker(Odometry):
    """Tracks noisy wheel odometry pose (x, y, theta) and trajectory history."""

    def __init__(self, L: float = 1.0, x0: float = 0.0, y0: float = 0.0, theta0: float = 0.0, noise_std: float = 0.04):
        super().__init__(L=L, x0=x0, y0=y0, theta0=theta0, noise_std=noise_std)
        self.path_x: List[float] = [float(x0)]
        self.path_y: List[float] = [float(y0)]
        self.path_theta: List[float] = [float(theta0)]

    def apply_increment(self, dx: float, dy: float, dtheta: float) -> Tuple[float, float, float]:
        """Integrate local odometry increment (dx, dy, dtheta) into global odom pose."""
        c, s = np.cos(self.theta), np.sin(self.theta)
        self.x += float(dx * c - dy * s)
        self.y += float(dx * s + dy * c)
        self.theta = float((self.theta + dtheta + np.pi) % (2.0 * np.pi) - np.pi)
        self.path_x.append(self.x)
        self.path_y.append(self.y)
        self.path_theta.append(self.theta)
        return self.x, self.y, self.theta

    def get_pose(self) -> Tuple[float, float, float]:
        return float(self.x), float(self.y), float(self.theta)

    def get_path(self) -> np.ndarray:
        return np.column_stack((self.path_x, self.path_y, self.path_theta))

    def reset(self, x0: float = 0.0, y0: float = 0.0, theta0: float = 0.0) -> None:
        super().reset(x0=x0, y0=y0, theta0=theta0)
        self.path_x = [float(x0)]
        self.path_y = [float(y0)]
        self.path_theta = [float(theta0)]

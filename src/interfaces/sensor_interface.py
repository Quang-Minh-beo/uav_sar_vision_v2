"""
LiDAR Sensor Interface & Simulated LiDAR Adapter.
Inherits teacher's Lidar class from src/teacher_base/lidar.py.
"""
from abc import ABC, abstractmethod
from typing import Any, Tuple, Union
import numpy as np

from src.teacher_base.lidar import Lidar


class LidarSensorInterface(ABC):
    """Abstract LiDAR sensor interface for simulation and future hardware."""

    @abstractmethod
    def scan(
        self,
        x: float,
        y: float,
        theta: float,
        obstacles: Any,
        return_free: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        pass


class SimulatedLidarAdapter(LidarSensorInterface):
    """Wraps teacher's Lidar ray-casting simulator."""

    def __init__(
        self,
        max_range: float = 12.0,
        num_beams: int = 180,
        steps_per_ray: int = 60,
        noise_std: float = 0.03,
    ):
        self.lidar = Lidar(
            max_range=max_range,
            num_beams=num_beams,
            steps_per_ray=steps_per_ray,
            noise_std=noise_std,
        )

    def scan(
        self,
        x: float,
        y: float,
        theta: float,
        obstacles: Any,
        return_free: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        return self.lidar.scan(x, y, theta, obstacles, return_free=return_free)

    @staticmethod
    def world_to_ego(pts_world: np.ndarray, x: float, y: float, theta: float) -> np.ndarray:
        if pts_world is None or len(pts_world) == 0:
            return np.empty((0, 2), dtype=float)
        dx = pts_world[:, 0] - x
        dy = pts_world[:, 1] - y
        c, s = np.cos(-theta), np.sin(-theta)
        return np.column_stack((c * dx - s * dy, s * dx + c * dy))

    @staticmethod
    def ego_to_world(pts_ego: np.ndarray, x: float, y: float, theta: float) -> np.ndarray:
        if pts_ego is None or len(pts_ego) == 0:
            return np.empty((0, 2), dtype=float)
        c, s = np.cos(theta), np.sin(theta)
        xw = c * pts_ego[:, 0] - s * pts_ego[:, 1] + x
        yw = s * pts_ego[:, 0] + c * pts_ego[:, 1] + y
        return np.column_stack((xw, yw))

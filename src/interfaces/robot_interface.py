"""
Robot Controller Interface & Differential Drive Adapter.
Inherits teacher's Differential_Robot without modifying its kinematics.
Includes an explicit FutureAckermannQCarStub for future hardware migration.
"""
from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np

from src.teacher_base.Robot import Differential_Robot


class RobotControllerInterface(ABC):
    """Abstract interface separating navigation/control from specific robot hardware."""

    @abstractmethod
    def set_wheel_velocities(self, v_l: float, v_r: float) -> None:
        pass

    @abstractmethod
    def set_twist(self, v: float, omega: float) -> None:
        pass

    @abstractmethod
    def step(self, dt: float) -> None:
        pass

    @abstractmethod
    def get_pose(self) -> Tuple[float, float, float]:
        pass

    @abstractmethod
    def get_velocities(self) -> Tuple[float, float, float, float]:
        """Returns (v, omega, v_l, v_r)."""
        pass

    @abstractmethod
    def get_odometry_increment(self, dt: float, slip_std: float = 0.05) -> Tuple[float, float, float]:
        pass

    @abstractmethod
    def get_corners(self) -> np.ndarray:
        pass

    @abstractmethod
    def reset(self) -> None:
        pass


class DifferentialDriveAdapter(RobotControllerInterface):
    """Adapter wrapping teacher's Differential_Robot."""

    def __init__(self, robot: Differential_Robot):
        self.robot = robot

    def set_wheel_velocities(self, v_l: float, v_r: float) -> None:
        self.robot.v_l = float(v_l)
        self.robot.v_r = float(v_r)
        self.robot.v = (self.robot.v_l + self.robot.v_r) / 2.0
        self.robot.omega = (self.robot.v_r - self.robot.v_l) / self.robot.L

    def set_twist(self, v: float, omega: float) -> None:
        half_l = self.robot.L / 2.0
        v_l = float(v) - float(omega) * half_l
        v_r = float(v) + float(omega) * half_l
        self.set_wheel_velocities(v_l, v_r)

    def step(self, dt: float) -> None:
        self.robot.update_pose(dt)

    def get_pose(self) -> Tuple[float, float, float]:
        return float(self.robot.x), float(self.robot.y), float(self.robot.theta)

    def get_velocities(self) -> Tuple[float, float, float, float]:
        v = (self.robot.v_l + self.robot.v_r) / 2.0
        omega = (self.robot.v_r - self.robot.v_l) / self.robot.L
        return float(v), float(omega), float(self.robot.v_l), float(self.robot.v_r)

    def get_odometry_increment(self, dt: float, slip_std: float = 0.05) -> Tuple[float, float, float]:
        return self.robot.get_odometry_increment(dt, slip_std=slip_std)

    def get_corners(self) -> np.ndarray:
        return self.robot.get_robot_corners(self.robot.x, self.robot.y, self.robot.theta)

    def reset(self) -> None:
        self.robot.reset()


class FutureAckermannQCarStub(RobotControllerInterface):
    """
    Placeholder for future Quanser QCar (Ackermann / Bicycle) hardware integration.
    NOTE: Differential Drive simulation is NOT kinematically equivalent to QCar Ackermann steering.
    A dedicated bicycle/Ackermann kinematic model and Quanser SDK adapter must be implemented
    in the hardware migration phase.
    """

    def __init__(self, wheelbase: float = 0.256):
        self.wheelbase = float(wheelbase)

    def set_wheel_velocities(self, v_l: float, v_r: float) -> None:
        raise NotImplementedError("FutureAckermannQCarStub is reserved for QCar hardware migration.")

    def set_twist(self, v: float, omega: float) -> None:
        raise NotImplementedError("FutureAckermannQCarStub is reserved for QCar hardware migration.")

    def step(self, dt: float) -> None:
        raise NotImplementedError("FutureAckermannQCarStub is reserved for QCar hardware migration.")

    def get_pose(self) -> Tuple[float, float, float]:
        raise NotImplementedError("FutureAckermannQCarStub is reserved for QCar hardware migration.")

    def get_velocities(self) -> Tuple[float, float, float, float]:
        raise NotImplementedError("FutureAckermannQCarStub is reserved for QCar hardware migration.")

    def get_odometry_increment(self, dt: float, slip_std: float = 0.05) -> Tuple[float, float, float]:
        raise NotImplementedError("FutureAckermannQCarStub is reserved for QCar hardware migration.")

    def get_corners(self) -> np.ndarray:
        raise NotImplementedError("FutureAckermannQCarStub is reserved for QCar hardware migration.")

    def reset(self) -> None:
        raise NotImplementedError("FutureAckermannQCarStub is reserved for QCar hardware migration.")

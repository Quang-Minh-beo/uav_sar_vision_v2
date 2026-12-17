"""Unit tests for MVP 1: Differential_Robot, Lidar, Collision, WorldEnvironment."""
import numpy as np
import matplotlib.patches as patches
import pytest

from src.teacher_base.Robot import Differential_Robot
from src.interfaces.robot_interface import DifferentialDriveAdapter, FutureAckermannQCarStub
from src.interfaces.sensor_interface import SimulatedLidarAdapter
from src.control.collision import check_full_body_collision, check_lidar_safety_collision
from src.integration.world import WorldEnvironment


def make_robot():
    return Differential_Robot(L=1.0, robot_length=2.0, robot_width=1.0, wheel_length=0.5, wheel_width=0.5)


def test_robot_straight_motion():
    robot = make_robot()
    adapter = DifferentialDriveAdapter(robot)
    adapter.set_wheel_velocities(1.0, 1.0)
    for _ in range(10):
        adapter.step(0.1)
    x, y, theta = adapter.get_pose()
    assert x == pytest.approx(1.0, abs=1e-6)
    assert y == pytest.approx(0.0, abs=1e-6)
    assert theta == pytest.approx(0.0, abs=1e-6)


def test_robot_in_place_rotation():
    robot = make_robot()
    adapter = DifferentialDriveAdapter(robot)
    # v_l = -0.5, v_r = 0.5 -> v=0, omega = (0.5 - (-0.5))/1.0 = 1.0 rad/s
    adapter.set_wheel_velocities(-0.5, 0.5)
    for _ in range(10):
        adapter.step(0.1)
    x, y, theta = adapter.get_pose()
    assert x == pytest.approx(0.0, abs=1e-6)
    assert y == pytest.approx(0.0, abs=1e-6)
    assert theta == pytest.approx(1.0, abs=1e-6)


def test_robot_turning_and_reset():
    robot = make_robot()
    adapter = DifferentialDriveAdapter(robot)
    adapter.set_twist(1.0, 0.5)
    for _ in range(15):
        adapter.step(0.1)
    x, y, theta = adapter.get_pose()
    assert x > 0.5 and y > 0.1 and theta > 0.2
    adapter.reset()
    assert adapter.get_pose() == (0.0, 0.0, 0.0)
    assert len(robot.x_data) == 0


def test_full_body_collision_rect_and_circle():
    robot = make_robot()
    rect = [patches.Rectangle((0.5, -0.4), 2.0, 2.0)]
    assert check_full_body_collision(robot, rect, pose=(0.0, 0.0, 0.0)) is True
    assert check_full_body_collision(robot, rect, pose=(-3.0, 0.0, 0.0)) is False

    circ = [patches.Circle((1.2, 0.0), 0.5)]
    assert check_full_body_collision(robot, circ, pose=(0.0, 0.0, 0.0)) is True
    assert check_full_body_collision(robot, circ, pose=(-2.0, 0.0, 0.0)) is False


def test_lidar_scan_range_angles_noise_and_transforms():
    world = WorldEnvironment()
    world.load_scenario("single_static")
    obs = world.get_all_obstacles()
    lidar_no_noise = SimulatedLidarAdapter(max_range=12.0, num_beams=180, steps_per_ray=60, noise_std=0.0)
    hits, free = lidar_no_noise.scan(0.0, 0.0, 0.0, obs, return_free=True)
    assert len(hits) > 0
    dists = np.hypot(hits[:, 0], hits[:, 1])
    assert np.all(dists <= 12.0 + 1e-6)
    assert np.all(dists >= 3.5)  # single_static rect starts at x=4.0

    # Ego <-> World transform round-trip
    ego = lidar_no_noise.world_to_ego(hits, 0.0, 0.0, 0.0)
    world_rt = lidar_no_noise.ego_to_world(ego, 0.0, 0.0, 0.0)
    assert np.allclose(hits, world_rt, atol=1e-6)

    # Noisy LiDAR
    lidar_noisy = SimulatedLidarAdapter(max_range=12.0, num_beams=180, steps_per_ray=60, noise_std=0.05)
    np.random.seed(42)
    hits_noisy = lidar_noisy.scan(0.0, 0.0, 0.0, obs)
    assert len(hits_noisy) > 0

    # LiDAR safety collision
    assert check_lidar_safety_collision(0.0, 0.0, 0.0, obs) is False
    assert check_lidar_safety_collision(3.6, 0.0, 0.0, obs, safety_front=0.8) is True


def test_future_qcar_stub_raises():
    stub = FutureAckermannQCarStub()
    with pytest.raises(NotImplementedError):
        stub.step(0.1)

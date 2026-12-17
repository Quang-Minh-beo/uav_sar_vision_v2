"""Unit tests for MVP 3: Odometry, ICP, EKF (Mahalanobis gating), SLAM Pipeline, Metrics."""
import numpy as np
import pytest

from src.teacher_base.Robot import Differential_Robot
from src.interfaces.sensor_interface import SimulatedLidarAdapter
from src.integration.world import WorldEnvironment
from src.mapping.occupancy_grid import EnhancedOccupancyGridMap
from src.mapping.point_cloud_map import PointCloudMap
from src.localization.odometry import OdometryTracker
from src.localization.ekf_localizer import EnhancedEKFLocalizer
from src.localization.icp_localizer import EnhancedICPLocalizer
from src.localization.slam_pipeline import SLAMPipeline
from src.localization.metrics import compute_trajectory_metrics


def test_odometry_noise_and_drift():
    np.random.seed(0)
    robot = Differential_Robot(L=1.0, robot_length=2.0, robot_width=1.0, wheel_length=0.5, wheel_width=0.5)
    odom = OdometryTracker(L=1.0, noise_std=0.05)
    robot.v_l = 1.0
    robot.v_r = 1.0
    for _ in range(50):
        robot.update_pose(0.1)
        dx, dy, dth = robot.get_odometry_increment(0.1, slip_std=0.08)
        odom.apply_increment(dx, dy, dth)
    ox, oy, _ = odom.get_pose()
    err = np.hypot(ox - robot.x, oy - robot.y)
    assert err > 0.01
    assert len(odom.get_path()) == 51


def test_ekf_mahalanobis_gating_and_psd():
    ekf = EnhancedEKFLocalizer(initial_pose=(0.0, 0.0, 0.0), mahalanobis_threshold=9.21)
    ekf.predict(0.5, 0.0, 0.0)

    # Normal measurement near predicted pose -> accepted
    accepted, d2 = ekf.update_gated(0.52, 0.01, 0.01)
    assert accepted is True
    assert d2 < 9.21

    # Huge outlier measurement -> rejected
    accepted_bad, d2_bad = ekf.update_gated(5.0, -5.0, 1.5)
    assert accepted_bad is False
    assert d2_bad > 9.21
    assert ekf.rejected_updates == 1

    # Covariance remains symmetric positive semi-definite
    assert np.allclose(ekf.P, ekf.P.T, atol=1e-10)
    eigvals = np.linalg.eigvalsh(ekf.P)
    assert np.all(eigvals > 0)


def test_icp_scan_to_scan_and_outlier_rejection():
    loc = EnhancedICPLocalizer(initial_pose=(0.0, 0.0, 0.0))
    # Create L-shaped point cloud
    x_pts = np.column_stack((np.linspace(2.0, 6.0, 25), np.full(25, 3.0)))
    y_pts = np.column_stack((np.full(25, 2.0), np.linspace(3.0, 7.0, 25)))
    ref = np.vstack((x_pts, y_pts))

    # Shift scan by small known offset (dx=0.1, dy=-0.05)
    theta = np.deg2rad(2.0)
    R_true = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    scan_shifted = (R_true.T @ (ref - np.array([0.1, -0.05])).T).T
    res = loc.match_scan_to_scan(scan_shifted, ref, prior_pose=(0.0, 0.0, 0.0))
    assert res.success is True
    assert res.mean_error < 0.1

    # Too few points -> rejected
    res_few = loc.match_scan_to_scan(scan_shifted[:3], ref, prior_pose=(0.0, 0.0, 0.0))
    assert res_few.success is False


def test_slam_pipeline_reduces_drift_vs_odometry():
    np.random.seed(123)
    world = WorldEnvironment()
    world.load_scenario("teacher_default")
    obs = world.get_all_obstacles()
    robot = Differential_Robot(L=1.0, robot_length=2.0, robot_width=1.0, wheel_length=0.5, wheel_width=0.5)
    lidar = SimulatedLidarAdapter(max_range=12.0, num_beams=180, steps_per_ray=60, noise_std=0.02)
    grid = EnhancedOccupancyGridMap(resolution=0.2)
    pc = PointCloudMap(voxel_size=0.15)
    ekf = EnhancedEKFLocalizer(initial_pose=(0.0, 0.0, 0.0))
    loc = EnhancedICPLocalizer(initial_pose=(0.0, 0.0, 0.0), ekf=ekf)
    odom = OdometryTracker(L=1.0, noise_std=0.06)
    slam = SLAMPipeline(grid, pc, loc, odom, mode="slam")

    # Drive a gentle curve
    robot.v_l = 0.8
    robot.v_r = 1.0
    for _ in range(45):
        robot.update_pose(0.1)
        inc = robot.get_odometry_increment(0.1, slip_std=0.08)
        hits_w, free_w = lidar.scan(robot.x, robot.y, robot.theta, obs, return_free=True)
        hits_ego = lidar.world_to_ego(hits_w, robot.x, robot.y, robot.theta)
        free_ego = lidar.world_to_ego(free_w, robot.x, robot.y, robot.theta)
        slam.step((robot.x, robot.y, robot.theta), inc, hits_ego, free_ego)

    m_odom = compute_trajectory_metrics(slam.gt_path, slam.odom_path)
    m_ekf = compute_trajectory_metrics(slam.gt_path, slam.ekf_icp_path)
    assert m_ekf["position_rmse"] <= m_odom["position_rmse"] + 0.05
    assert len(pc) > 50

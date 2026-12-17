"""
Integration tests for MVP 1 + MVP 2 + MVP 3 and GUI initialization.
Covers all 6 integration chains:
1. Robot + LiDAR
2. LiDAR + Mapping
3. Mapping + A*
4. A* + DWA
5. Odometry + ICP + EKF
6. SLAM + Navigation
"""
import numpy as np
import pytest

from src.integration.simulator import AutonomousRobotSimulator, load_config


def test_integration_robot_lidar_mapping():
    sim = AutonomousRobotSimulator(scenario="teacher_default", slam_mode="mapping_gt")
    sim.set_manual_command(1.0, 1.0)
    for _ in range(20):
        tel = sim.step()
    assert tel.collision_count == 0
    assert len(sim.point_cloud) > 50
    assert np.any(sim.grid_map.log_odds > 0.5)
    assert np.any(sim.grid_map.log_odds < -0.2)


def test_integration_mapping_astar_dwa_goal_reach():
    np.random.seed(42)
    sim = AutonomousRobotSimulator(scenario="single_static", slam_mode="mapping_gt")
    sim.set_goal((9.0, 0.0))
    for _ in range(350):
        tel = sim.step()
        if tel.goal_reached:
            break
    assert sim.goal_reached is True
    assert sim.collision_count == 0


def test_integration_slam_navigation_end_to_end():
    np.random.seed(7)
    sim = AutonomousRobotSimulator(scenario="teacher_default", slam_mode="slam")
    sim.set_goal((7.0, 4.0))
    for _ in range(350):
        tel = sim.step()
        if tel.goal_reached:
            break
    metrics = sim.get_summary_metrics()
    assert metrics["goal_reached"] is True
    assert metrics["collision_count"] == 0
    assert metrics["ekf_icp"]["position_rmse"] < 0.6


def test_integration_no_path_scenario():
    sim = AutonomousRobotSimulator(scenario="no_path", slam_mode="slam")
    sim.set_goal((12.0, 12.0))
    for _ in range(30):
        tel = sim.step()
    assert sim.goal_reached is False
    assert tel.nav_status in ("NO_PATH", "STUCK_SAFE_STOP")
    assert tel.collision_count == 0


def test_gui_initialization_and_render_smoke():
    import tkinter as tk
    from src.gui.simulator_gui import UnifiedRobotGUI

    try:
        root = tk.Tk()
    except tk.TclError as e:
        pytest.skip(f"Tk display not available: {e}")

    root.withdraw()
    sim = AutonomousRobotSimulator(scenario="empty", slam_mode="slam")
    gui = UnifiedRobotGUI(root, sim)
    sim.set_goal((3.0, 0.0))
    tel = sim.step()
    gui._render_telemetry(tel)
    root.update_idletasks()
    root.destroy()

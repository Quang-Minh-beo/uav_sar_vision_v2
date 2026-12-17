"""Unit tests for MVP 2: PointCloudMap, OccupancyGridMap, AStarPlanner, EnhancedDWAPlanner."""
import numpy as np
import pytest

from src.teacher_base.Robot import Differential_Robot
from src.mapping.point_cloud_map import PointCloudMap
from src.mapping.occupancy_grid import EnhancedOccupancyGridMap
from src.planning.astar_planner import AStarPlanner
from src.planning.dwa_planner import EnhancedDWAPlanner
from src.interfaces.sensor_interface import SimulatedLidarAdapter
from src.integration.world import WorldEnvironment


def test_point_cloud_deduplication_and_filtering():
    pc = PointCloudMap(voxel_size=0.2, max_points=100)
    pts = np.array([
        [0.05, 0.05],   # too close (< 0.15)
        [2.01, 2.01],
        [2.05, 2.05],   # same voxel as [2.01, 2.01]
        [5.0, 5.0],
        [20.0, 0.0],    # out of range (> 12.0)
    ])
    pc.add_scan_world(pts, robot_pose=(0.0, 0.0, 0.0), min_range=0.15, max_range=12.0)
    out = pc.get_points()
    assert len(out) == 2
    pc.reset()
    assert len(pc) == 0


def test_occupancy_grid_bresenham_log_odds_save_load(tmp_path):
    grid = EnhancedOccupancyGridMap(x_min=-10, x_max=10, y_min=-10, y_max=10, resolution=0.5)
    hits = np.array([[5.0, 0.0]])
    free = np.array([[0.0, 5.0]])
    for _ in range(3):
        grid.update(0.0, 0.0, hits, free)

    states = grid.get_cell_states()
    r_hit, c_hit = grid.world_to_grid(5.0, 0.0)
    r_mid, c_mid = grid.world_to_grid(2.5, 0.0)
    r_unk, c_unk = grid.world_to_grid(-5.0, -5.0)
    assert states[r_hit, c_hit] == EnhancedOccupancyGridMap.OCCUPIED
    assert states[r_mid, c_mid] == EnhancedOccupancyGridMap.FREE
    assert states[r_unk, c_unk] == EnhancedOccupancyGridMap.UNKNOWN

    # Unknown must NOT be treated as Free by default
    mask_strict = grid.get_inflated_obstacle_mask(inflation_radius=0.5, treat_unknown_as_occupied=True)
    assert mask_strict[r_unk, c_unk] == True
    assert mask_strict[r_mid, c_mid] == False

    # Save and reload
    npz_path = tmp_path / "test_map.npz"
    grid.save_to_npz(str(npz_path))
    grid2 = EnhancedOccupancyGridMap()
    grid2.load_from_npz(str(npz_path))
    assert grid2.width == grid.width
    assert grid2.height == grid.height
    assert np.allclose(grid2.get_probability_map(), grid.get_probability_map(), atol=1e-4)


def test_astar_planning_and_no_path():
    grid = EnhancedOccupancyGridMap(x_min=-10, x_max=10, y_min=-10, y_max=10, resolution=0.5)
    # Mark entire grid free
    grid.log_odds.fill(-2.0)
    # Add vertical wall at x=2.0 from y=-4 to y=4
    for y in np.linspace(-4.0, 4.0, 25):
        r, c = grid.world_to_grid(2.0, y)
        grid.log_odds[r, c] = 4.0

    planner = AStarPlanner(robot_radius=0.6, inflation_margin=0.2, allow_unknown=False)
    path = planner.plan(grid, (-3.0, 0.0), (6.0, 0.0))
    assert path is not None
    assert len(path) >= 3
    assert planner.is_path_valid(path, grid) is True

    # Place a blocking obstacle on the planned path -> is_path_valid must become False
    mid_pt = path[len(path) // 2]
    rm, cm = grid.world_to_grid(mid_pt[0], mid_pt[1])
    grid.log_odds[rm, cm] = 4.0
    assert planner.is_path_valid(path, grid) is False

    # Completely sealed goal -> returns None
    for angle in np.linspace(0, 2 * np.pi, 32, endpoint=False):
        r, c = grid.world_to_grid(6.0 + 1.0 * np.cos(angle), 0.0 + 1.0 * np.sin(angle))
        grid.log_odds[r, c] = 4.0
    no_path = planner.plan(grid, (-3.0, 0.0), (6.0, 0.0))
    assert no_path is None


def test_dwa_lidar_avoidance_and_safe_stop():
    robot = Differential_Robot(L=1.0, robot_length=2.0, robot_width=1.0, wheel_length=0.5, wheel_width=0.5)
    world = WorldEnvironment()
    world.load_scenario("single_static")
    obs = world.get_all_obstacles()
    lidar = SimulatedLidarAdapter(max_range=12.0, num_beams=180, steps_per_ray=60, noise_std=0.0)
    dwa = EnhancedDWAPlanner(robot, dt=0.1, predict_time=2.0, safety_margin=0.35)

    # Normal goal avoidance
    hits = lidar.scan(robot.x, robot.y, robot.theta, obs)
    vl, vr, traj, is_safe = dwa.plan_with_lidar(goal=(9.0, 0.0), lidar_points_world=hits)
    assert is_safe is True
    assert traj is not None

    # Boxed-in scenario -> no safe trajectory -> safe stop (0, 0)
    world.load_scenario("no_path")
    obs_box = world.get_all_obstacles()
    hits_box = lidar.scan(0.0, 0.0, 0.0, obs_box)
    # Place robot close to wall inside box so forward trajectories collide
    dwa.max_speed = 1.5
    dwa.min_speed = 0.2  # force forward only to verify safe stop
    vl_s, vr_s, traj_s, is_safe_s = dwa.plan_with_lidar(goal=(10.0, 0.0), pose=(2.2, 0.0, 0.0), lidar_points_world=hits_box)
    assert is_safe_s is False
    assert vl_s == 0.0 and vr_s == 0.0

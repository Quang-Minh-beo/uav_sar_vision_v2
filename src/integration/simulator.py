"""
Integrated Autonomous Mobile Robot Simulator Engine.
Decouples all simulation, SLAM, A*, DWA, and collision logic from the GUI.
"""
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import yaml

from src.teacher_base.Robot import Differential_Robot
from src.interfaces.robot_interface import DifferentialDriveAdapter
from src.interfaces.sensor_interface import SimulatedLidarAdapter
from src.control.collision import check_full_body_collision
from src.integration.world import WorldEnvironment
from src.mapping.occupancy_grid import EnhancedOccupancyGridMap
from src.mapping.point_cloud_map import PointCloudMap
from src.planning.astar_planner import AStarPlanner
from src.planning.dwa_planner import EnhancedDWAPlanner
from src.planning.ann_planner import ANN_Planner
from src.planning.hybrid_ann_dwa_planner import HybridANNDWAPlanner
from src.localization.odometry import OdometryTracker
from src.localization.ekf_localizer import EnhancedEKFLocalizer
from src.localization.icp_localizer import EnhancedICPLocalizer
from src.localization.slam_pipeline import SLAMPipeline
from src.localization.metrics import compute_trajectory_metrics, compute_mapping_quality


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    if config_path is None:
        default_path = Path(__file__).resolve().parents[2] / "config" / "config.yaml"
        config_path = str(default_path)
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class StepTelemetry:
    step_count: int
    gt_pose: Tuple[float, float, float]
    active_pose: Tuple[float, float, float]
    odom_pose: Tuple[float, float, float]
    icp_only_pose: Tuple[float, float, float]
    ekf_pose: Tuple[float, float, float]
    v: float
    omega: float
    v_l: float
    v_r: float
    collision: bool
    collision_count: int
    goal: Optional[Tuple[float, float]]
    goal_reached: bool
    auto_mode: bool
    slam_mode: str
    nav_status: str
    lidar_status: str
    mapping_status: str
    localization_status: str
    min_clearance: float
    step_time_ms: float
    hits_world: np.ndarray
    hits_ego: np.ndarray
    global_path: Optional[np.ndarray]
    dwa_traj: Optional[np.ndarray]


class AutonomousRobotSimulator:
    """Headless simulation engine for MVP 1 + MVP 2 + MVP 3."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        scenario: str = "teacher_default",
        slam_mode: str = "slam",
        local_planner: Optional[str] = None,
        weights_path: Optional[str] = None,
    ):
        self.cfg = config if config is not None else load_config()
        sim_cfg = self.cfg["simulation"]
        rob_cfg = self.cfg["robot"]
        lid_cfg = self.cfg["lidar"]
        map_cfg = self.cfg["mapping"]
        ast_cfg = self.cfg["planning"]["astar"]
        dwa_cfg = self.cfg["planning"]["dwa"]
        loc_cfg = self.cfg["localization"]

        self.dt = float(sim_cfg["dt"])
        self.bounds = tuple(float(x) for x in sim_cfg["world_bounds"])
        self.goal_tolerance = float(sim_cfg["goal_tolerance"])

        self.world = WorldEnvironment(bounds=self.bounds)
        self.world.load_scenario(scenario)
        self.scenario_name = scenario

        self.robot = Differential_Robot(
            L=float(rob_cfg["L"]),
            robot_length=float(rob_cfg["robot_length"]),
            robot_width=float(rob_cfg["robot_width"]),
            wheel_length=float(rob_cfg["wheel_length"]),
            wheel_width=float(rob_cfg["wheel_width"]),
        )
        self.robot_adapter = DifferentialDriveAdapter(self.robot)
        self.lidar = SimulatedLidarAdapter(
            max_range=float(lid_cfg["max_range"]),
            num_beams=int(lid_cfg["num_beams"]),
            steps_per_ray=int(lid_cfg["steps_per_ray"]),
            noise_std=float(lid_cfg["noise_std"]),
        )

        self.grid_map = EnhancedOccupancyGridMap(
            x_min=self.bounds[0],
            x_max=self.bounds[1],
            y_min=self.bounds[2],
            y_max=self.bounds[3],
            resolution=float(map_cfg["resolution"]),
            wall_mode=str(map_cfg["wall_mode"]),
        )
        self.point_cloud = PointCloudMap(
            voxel_size=float(map_cfg["point_cloud_voxel_size"]),
            max_points=int(map_cfg["point_cloud_max_points"]),
        )

        robot_radius = float(np.hypot(self.robot.robot_length / 2.0, self.robot.robot_width / 2.0))
        self.astar = AStarPlanner(
            robot_radius=robot_radius,
            inflation_margin=float(ast_cfg["inflation_margin"]),
            allow_unknown=bool(ast_cfg["allow_unknown"]),
        )
        self.replan_interval = int(ast_cfg["replan_interval_steps"])

        self.dwa = EnhancedDWAPlanner(
            robot=self.robot,
            dt=self.dt,
            predict_time=float(dwa_cfg["predict_time"]),
            grid_map=self.grid_map,
            safety_margin=float(dwa_cfg["safety_margin"]),
            lookahead_distance=float(dwa_cfg["lookahead_distance"]),
        )
        self.dwa.max_speed = float(dwa_cfg["max_speed"])
        self.dwa.min_speed = float(dwa_cfg["min_speed"])
        self.dwa.max_yawrate = float(dwa_cfg["max_yawrate"])
        self.dwa.max_accel = float(dwa_cfg["max_accel"])
        self.dwa.max_dyawrate = float(dwa_cfg["max_dyawrate"])
        self.dwa.v_sample_res = float(dwa_cfg["v_sample_res"])
        self.dwa.w_sample_res = float(dwa_cfg["w_sample_res"])
        self.dwa.alpha = float(dwa_cfg["alpha"])
        self.dwa.beta = float(dwa_cfg["beta"])
        self.dwa.gamma = float(dwa_cfg["gamma"])

        ann_cfg = self.cfg["planning"].get("ann", {})
        resolved_weights = weights_path if weights_path is not None else ann_cfg.get("weights_path", "models/hybrid_ann_dwa_weights.npz")
        if resolved_weights and not Path(resolved_weights).is_absolute():
            candidate = Path(__file__).resolve().parents[2] / resolved_weights
            if candidate.exists():
                resolved_weights = str(candidate)

        self.ann = ANN_Planner(
            robot=self.robot,
            weights_path=resolved_weights,
            dt=self.dt,
            grid_map=self.grid_map,
            lidar_max_range=float(lid_cfg["max_range"]),
            lidar_num_beams=int(lid_cfg["num_beams"]),
            safety_margin=float(dwa_cfg["safety_margin"]),
            max_speed=float(dwa_cfg["max_speed"]),
            omega_max=float(ann_cfg.get("omega_max", 1.5)),
            num_lidar_sectors=int(ann_cfg.get("num_lidar_sectors", 24)),
            lookahead_distance=float(dwa_cfg["lookahead_distance"]),
        )
        self.hybrid = HybridANNDWAPlanner(
            ann_planner=self.ann,
            dwa_planner=self.dwa,
            k_ann_dev=float(ann_cfg.get("k_ann_dev", 0.4)),
        )
        self.local_planner_mode = str(
            local_planner if local_planner is not None else self.cfg["planning"].get("local_planner", "dwa")
        ).lower()
        if self.local_planner_mode not in ("dwa", "ann", "hybrid"):
            raise ValueError(f"Unknown local_planner: {self.local_planner_mode}")

        self.slip_std = float(loc_cfg["odometry"]["slip_std"])
        ekf_cfg = loc_cfg["ekf"]
        icp_cfg = loc_cfg["icp"]
        self.ekf = EnhancedEKFLocalizer(
            initial_pose=(0.0, 0.0, 0.0),
            q_xy=float(ekf_cfg["q_xy"]),
            q_theta_deg=float(ekf_cfg["q_theta_deg"]),
            r_xy=float(ekf_cfg["r_xy"]),
            r_theta_deg=float(ekf_cfg["r_theta_deg"]),
            mahalanobis_threshold=float(ekf_cfg["mahalanobis_threshold"]),
        )
        self.localizer = EnhancedICPLocalizer(
            initial_pose=(0.0, 0.0, 0.0),
            ekf=self.ekf,
            max_iterations=int(icp_cfg["max_iterations"]),
            tolerance=float(icp_cfg["tolerance"]),
            distance_threshold=float(icp_cfg["distance_threshold"]),
            min_inliers=int(icp_cfg["min_inliers"]),
            min_inlier_ratio=float(icp_cfg["min_inlier_ratio"]),
            max_mean_error=float(icp_cfg["max_mean_error"]),
            max_trans_jump=float(icp_cfg["max_trans_jump"]),
            max_rot_jump_deg=float(icp_cfg["max_rot_jump_deg"]),
        )
        self.odom_tracker = OdometryTracker(L=self.robot.L, noise_std=self.slip_std)
        self.slam = SLAMPipeline(
            grid_map=self.grid_map,
            point_cloud=self.point_cloud,
            localizer=self.localizer,
            odom_tracker=self.odom_tracker,
            mode=slam_mode,
            lidar_max_range=self.lidar.lidar.max_range,
        )

        # Runtime state
        self.step_count = 0
        self.auto_mode = False
        self.goal: Optional[Tuple[float, float]] = None
        self.goal_reached = False
        self.global_path: Optional[np.ndarray] = None
        self.last_dwa_traj: Optional[np.ndarray] = None
        self.collision = False
        self.collision_count = 0
        self.nav_status = "IDLE"
        self.step_times_ms: List[float] = []
        self.min_clearances: List[float] = []
        self.last_hits_ego = np.empty((0, 2), dtype=float)
        self.last_hits_world = np.empty((0, 2), dtype=float)

        # Initial LiDAR scan so map is seeded at t=0
        self._sense_and_slam(odom_increment=(0.0, 0.0, 0.0))

    def set_goal(self, goal_xy: Tuple[float, float]) -> None:
        self.goal = (float(goal_xy[0]), float(goal_xy[1]))
        self.goal_reached = False
        self.auto_mode = True
        self.global_path = None
        self.nav_status = "PLANNING"
        self._replan_global_path()

    def clear_goal(self) -> None:
        self.goal = None
        self.goal_reached = False
        self.auto_mode = False
        self.global_path = None
        self.last_dwa_traj = None
        self.robot_adapter.set_wheel_velocities(0.0, 0.0)
        self.nav_status = "IDLE"

    def set_manual_command(self, v_l: float, v_r: float) -> None:
        self.auto_mode = False
        self.robot_adapter.set_wheel_velocities(v_l, v_r)
        self.nav_status = "MANUAL"

    def set_slam_mode(self, mode: str) -> None:
        self.slam.set_mode(mode)

    def set_local_planner(self, mode: str) -> None:
        mode = str(mode).lower()
        if mode not in ("dwa", "ann", "hybrid"):
            raise ValueError(f"Unknown local_planner: {mode}")
        self.local_planner_mode = mode

    def reset(self, reset_maps: bool = True) -> None:
        self.robot_adapter.reset()
        self.ann.reset()
        self.hybrid.reset()
        self.world.load_scenario(self.scenario_name)
        self.slam.reset(initial_pose=(0.0, 0.0, 0.0), reset_maps=reset_maps)
        self.step_count = 0
        self.auto_mode = False
        self.goal = None
        self.goal_reached = False
        self.global_path = None
        self.last_dwa_traj = None
        self.collision = False
        self.collision_count = 0
        self.nav_status = "IDLE"
        self.step_times_ms.clear()
        self.min_clearances.clear()
        self._sense_and_slam(odom_increment=(0.0, 0.0, 0.0))

    def _get_active_pose(self) -> Tuple[float, float, float]:
        if self.slam.mode == "mapping_gt":
            return self.robot_adapter.get_pose()
        elif self.slam.mode == "odom_only":
            return self.odom_tracker.get_pose()
        return self.localizer.get_pose()

    def _replan_global_path(self) -> None:
        if self.goal is None:
            self.global_path = None
            return
        pose = self._get_active_pose()
        start_xy = (pose[0], pose[1])
        # First try strict known-free planning
        path = self.astar.plan(self.grid_map, start_xy, self.goal, allow_unknown=False)
        if path is None:
            # Allow planning through unknown space while still strictly avoiding occupied cells
            path = self.astar.plan(self.grid_map, start_xy, self.goal, allow_unknown=True)
        self.global_path = path
        if path is None:
            self.nav_status = "NO_PATH"

    def _sense_and_slam(self, odom_increment: Tuple[float, float, float]) -> Dict:
        gt_pose = self.robot_adapter.get_pose()
        obs_all = self.world.get_all_obstacles()
        hits_w, free_w = self.lidar.scan(gt_pose[0], gt_pose[1], gt_pose[2], obs_all, return_free=True)
        hits_ego = self.lidar.world_to_ego(hits_w, *gt_pose)
        free_ego = self.lidar.world_to_ego(free_w, *gt_pose)

        slam_out = self.slam.step(gt_pose, odom_increment, hits_ego, free_ego)
        self.last_hits_ego = hits_ego
        self.last_hits_world = slam_out["hits_world"]
        return slam_out

    def step(self) -> StepTelemetry:
        t0 = time.perf_counter()
        self.step_count += 1

        # 1. Move dynamic obstacles
        self.world.step_dynamic_obstacles(self.dt)

        active_pose = self._get_active_pose()

        # 2. Autonomous Navigation (A* + DWA with LiDAR)
        if self.auto_mode and self.goal is not None and not self.goal_reached:
            dist_to_goal = float(np.hypot(self.goal[0] - active_pose[0], self.goal[1] - active_pose[1]))
            if dist_to_goal <= self.goal_tolerance:
                self.goal_reached = True
                self.auto_mode = False
                self.robot_adapter.set_wheel_velocities(0.0, 0.0)
                self.last_dwa_traj = None
                self.nav_status = "GOAL_REACHED"
            else:
                if (
                    self.global_path is None
                    or self.step_count % self.replan_interval == 0
                    or not self.astar.is_path_valid(self.global_path, self.grid_map, allow_unknown=True)
                ):
                    self._replan_global_path()

                if self.global_path is None:
                    self.robot_adapter.set_wheel_velocities(0.0, 0.0)
                    self.last_dwa_traj = None
                    self.nav_status = "NO_PATH"
                else:
                    if self.local_planner_mode == "ann":
                        vl, vr, traj, is_safe = self.ann.plan_with_lidar(
                            goal=self.goal,
                            pose=active_pose,
                            lidar_points_world=self.last_hits_world,
                            global_path=self.global_path,
                        )
                    elif self.local_planner_mode == "hybrid":
                        vl, vr, traj, is_safe = self.hybrid.plan_with_lidar(
                            goal=self.goal,
                            pose=active_pose,
                            lidar_points_world=self.last_hits_world,
                            global_path=self.global_path,
                        )
                    else:
                        vl, vr, traj, is_safe = self.dwa.plan_with_lidar(
                            goal=self.goal,
                            pose=active_pose,
                            lidar_points_world=self.last_hits_world,
                            global_path=self.global_path,
                        )
                    if is_safe:
                        self.robot_adapter.set_wheel_velocities(vl, vr)
                        self.last_dwa_traj = traj
                        self.nav_status = f"NAV ({self.local_planner_mode.upper()})"
                    else:
                        # Safe stop when no collision-free trajectory is available
                        self.robot_adapter.set_wheel_velocities(0.0, 0.0)
                        self.last_dwa_traj = None
                        self.nav_status = "STUCK_SAFE_STOP"

        # 3. Kinematic step & full-body collision guard
        prev_pose = self.robot_adapter.get_pose()
        self.robot_adapter.step(self.dt)
        new_pose = self.robot_adapter.get_pose()

        obs_all = self.world.get_all_obstacles()
        is_coll = check_full_body_collision(self.robot, obs_all, pose=new_pose)
        self.collision = is_coll
        if is_coll:
            self.collision_count += 1
            # Revert colliding motion and zero velocities
            self.robot.x, self.robot.y, self.robot.theta = prev_pose
            self.robot_adapter.set_wheel_velocities(0.0, 0.0)
            odom_inc = (0.0, 0.0, 0.0)
        else:
            odom_inc = self.robot_adapter.get_odometry_increment(self.dt, slip_std=self.slip_std)

        # 4. LiDAR scan + SLAM/Mapping update
        slam_out = self._sense_and_slam(odom_increment=odom_inc)

        # 5. Compute clearance & timing telemetry
        if len(self.last_hits_ego) > 0:
            min_clr = float(np.min(np.hypot(self.last_hits_ego[:, 0], self.last_hits_ego[:, 1])))
        else:
            min_clr = float(self.lidar.lidar.max_range)
        self.min_clearances.append(min_clr)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.step_times_ms.append(dt_ms)

        v, omega, vl, vr = self.robot_adapter.get_velocities()
        icp_res = slam_out["icp_result"]
        loc_status = (
            f"ICP ok (err={icp_res.mean_error:.3f}m)"
            if icp_res.success
            else f"ICP {icp_res.reason}"
        )

        return StepTelemetry(
            step_count=self.step_count,
            gt_pose=slam_out["gt_pose"],
            active_pose=slam_out["active_pose"],
            odom_pose=slam_out["odom_pose"],
            icp_only_pose=slam_out["icp_only_pose"],
            ekf_pose=slam_out["ekf_pose"],
            v=v,
            omega=omega,
            v_l=vl,
            v_r=vr,
            collision=self.collision,
            collision_count=self.collision_count,
            goal=self.goal,
            goal_reached=self.goal_reached,
            auto_mode=self.auto_mode,
            slam_mode=self.slam.mode,
            nav_status=self.nav_status,
            lidar_status=f"{len(self.last_hits_ego)} hits | min={min_clr:.2f}m",
            mapping_status=f"PC={len(self.point_cloud)} | Wall={self.grid_map.wall_mode}",
            localization_status=loc_status,
            min_clearance=min_clr,
            step_time_ms=dt_ms,
            hits_world=self.last_hits_world,
            hits_ego=self.last_hits_ego,
            global_path=self.global_path,
            dwa_traj=self.last_dwa_traj,
        )

    def get_summary_metrics(self) -> Dict[str, Any]:
        ekf_m = compute_trajectory_metrics(self.slam.gt_path, self.slam.ekf_icp_path)
        odom_m = compute_trajectory_metrics(self.slam.gt_path, self.slam.odom_path)
        icp_m = compute_trajectory_metrics(self.slam.gt_path, self.slam.icp_path)
        map_q = compute_mapping_quality(self.grid_map, self.world.get_all_obstacles())

        gt_arr = np.asarray(self.slam.gt_path, dtype=float)
        diffs = np.diff(gt_arr[:, :2], axis=0) if len(gt_arr) > 1 else np.empty((0, 2))
        path_length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1]))) if len(diffs) > 0 else 0.0
        avg_ms = float(np.mean(self.step_times_ms)) if self.step_times_ms else 0.0
        fps = float(1000.0 / avg_ms) if avg_ms > 1e-6 else 0.0

        return {
            "scenario": self.scenario_name,
            "slam_mode": self.slam.mode,
            "steps": self.step_count,
            "goal_reached": self.goal_reached,
            "nav_status": self.nav_status,
            "collision_count": self.collision_count,
            "path_length_m": path_length,
            "min_clearance_m": float(np.min(self.min_clearances)) if self.min_clearances else 0.0,
            "ekf_icp": ekf_m,
            "odom_only": odom_m,
            "icp_only": icp_m,
            "mapping_quality": map_q,
            "mean_icp_error_m": float(np.mean(self.slam.icp_errors)) if self.slam.icp_errors else 0.0,
            "avg_step_time_ms": avg_ms,
            "sim_fps": fps,
        }

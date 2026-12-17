"""
Enhanced DWA Local Planner inheriting teacher's DWA_Planner (GridMap V4).
Upgrades:
- Integrates A* Global Path via lookahead target selection
- Evaluates obstacle clearance from real-time LiDAR hit points (world frame) + GridMap
- Uses full robot footprint circumradius + safety_margin
- Safe stop (0, 0) when no collision-free trajectory exists
"""
from typing import Optional, Tuple
import numpy as np

from src.teacher_base.DWA_planner import DWA_Planner


class EnhancedDWAPlanner(DWA_Planner):
    """DWA local planner integrated with A* global path and LiDAR point obstacles."""

    def __init__(
        self,
        robot,
        obstacles=None,
        dt: float = 0.1,
        predict_time: float = 2.0,
        grid_map=None,
        safety_margin: float = 0.35,
        lookahead_distance: float = 2.5,
    ):
        super().__init__(
            robot=robot,
            obstacles=obstacles,
            dt=dt,
            predict_time=predict_time,
            grid_map=grid_map,
            safety_margin=safety_margin,
        )
        # Full robot bounding radius (corner-to-center) for safe rectangular footprint clearance
        self.robot_radius = float(np.hypot(self.robot.robot_length / 2.0, self.robot.robot_width / 2.0))
        self.lookahead_distance = float(lookahead_distance)

        # Tuned defaults for smooth differential-drive navigation
        self.max_speed = 1.5
        self.min_speed = -0.4
        self.max_yawrate = 2.2
        self.max_accel = 0.8
        self.max_dyawrate = 3.0
        self.v_sample_res = 0.1
        self.w_sample_res = 0.15
        self.alpha = 0.7
        self.beta = 0.05
        self.gamma = 0.1

    def select_lookahead_target(
        self,
        pose: Tuple[float, float, float],
        goal: Tuple[float, float],
        global_path: Optional[np.ndarray],
    ) -> Tuple[float, float]:
        if global_path is None or len(global_path) == 0:
            return float(goal[0]), float(goal[1])

        rx, ry, _ = pose
        dists = np.hypot(global_path[:, 0] - rx, global_path[:, 1] - ry)
        nearest_idx = int(np.argmin(dists))

        for idx in range(nearest_idx, len(global_path)):
            if dists[idx] >= self.lookahead_distance:
                return float(global_path[idx, 0]), float(global_path[idx, 1])

        return float(global_path[-1, 0]), float(global_path[-1, 1])

    def plan_with_lidar(
        self,
        goal: Tuple[float, float],
        pose: Optional[Tuple[float, float, float]] = None,
        lidar_points_world: Optional[np.ndarray] = None,
        global_path: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, Optional[np.ndarray], bool]:
        """
        Compute safe wheel velocities (v_l, v_r), best_traj (N, 3), and is_safe flag.
        Uses LiDAR points + GridMap (never ground-truth obstacle geometry unless grid_map & lidar are absent).
        """
        if pose is not None:
            x, y, theta = pose
        else:
            x, y, theta = self.robot.x, self.robot.y, self.robot.theta

        target = self.select_lookahead_target((x, y, theta), goal, global_path)

        v_current = (self.robot.v_l + self.robot.v_r) / 2.0
        omega_current = (self.robot.v_r - self.robot.v_l) / self.robot.L

        Vs = [self.min_speed, self.max_speed, -self.max_yawrate, self.max_yawrate]
        Vd = [
            max(self.min_speed, v_current - self.max_accel * self.dt),
            min(self.max_speed, v_current + self.max_accel * self.dt),
            max(-self.max_yawrate, omega_current - self.max_dyawrate * self.dt),
            min(self.max_yawrate, omega_current + self.max_dyawrate * self.dt),
        ]
        dw = [
            max(Vs[0], Vd[0]),
            min(Vs[1], Vd[1]),
            max(Vs[2], Vd[2]),
            min(Vs[3], Vd[3]),
        ]

        v_samples = np.arange(dw[0], dw[1] + 1e-9, self.v_sample_res)
        w_samples = np.arange(dw[2], dw[3] + 1e-9, self.w_sample_res)

        obs_pts_list = []
        if lidar_points_world is not None and len(lidar_points_world) > 0:
            lp = np.asarray(lidar_points_world, dtype=float)
            search_r = self.max_speed * self.predict_time + self.robot_radius + self.safety_margin + 1.5
            mask = (lp[:, 0] - x) ** 2 + (lp[:, 1] - y) ** 2 <= search_r ** 2
            if np.any(mask):
                obs_pts_list.append(lp[mask])

        if self.grid_map is not None:
            g_obs = self._extract_grid_obstacles(x, y)
            if len(g_obs) > 0:
                obs_pts_list.append(g_obs)

        if obs_pts_list:
            combined_obs = np.vstack(obs_pts_list)
            rects, circles = np.empty((0, 4)), np.empty((0, 3))
        else:
            combined_obs = np.empty((0, 2))
            rects, circles = np.empty((0, 4)), np.empty((0, 3))

        best_score = -np.inf
        best_v = 0.0
        best_w = 0.0
        best_traj = None

        for v in v_samples:
            for w in w_samples:
                # Skip near-zero motion unless needed
                if abs(v) < 1e-3 and abs(w) < 1e-3:
                    continue
                traj = self.generate_trajectory(x, y, theta, v, w)
                dist_cost = self.calc_obstacle_cost(traj, rects, circles, combined_obs)
                if dist_cost <= 0.0:
                    continue

                goal_cost = self.calc_to_goal_cost(traj, target)
                vel_cost = abs(v) if v >= 0 else -0.5 * abs(v)
                score = self.alpha * goal_cost + self.beta * dist_cost + self.gamma * vel_cost

                if score > best_score:
                    best_score = score
                    best_v = float(v)
                    best_w = float(w)
                    best_traj = traj

        if best_traj is None:
            # No safe trajectory found -> safe stop
            return 0.0, 0.0, None, False

        half_l = self.robot.L / 2.0
        v_l = best_v - best_w * half_l
        v_r = best_v + best_w * half_l
        return float(v_l), float(v_r), best_traj, True

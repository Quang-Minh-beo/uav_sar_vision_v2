"""
Hybrid ANN + DWA Planner (DRL-Guided Safety-Shielded Local Planner).
Combines:
1. ANN_Planner (PPO policy): proposes strategic, fast, smooth (v_ann, omega_ann).
2. EnhancedDWAPlanner: acts as a kinematic Safety Shield & Local Refiner:
   - Fast-path: checks ANN trajectory against full robot footprint + safety_margin.
     If safe, executes ANN command directly without exhaustive grid search.
   - Override/Refinement: if ANN trajectory is unsafe, searches DWA's dynamic
     window for the collision-free trajectory closest to ANN's intent.
"""
from typing import Optional, Tuple
import numpy as np

from src.planning.ann_planner import ANN_Planner
from src.planning.dwa_planner import EnhancedDWAPlanner


class HybridANNDWAPlanner:
    """Two-tier Hybrid ANN + DWA local planner."""

    def __init__(
        self,
        ann_planner: ANN_Planner,
        dwa_planner: EnhancedDWAPlanner,
        k_ann_dev: float = 0.4,
    ):
        self.ann = ann_planner
        self.dwa = dwa_planner
        self.k_ann_dev = float(k_ann_dev)

        self.total_steps = 0
        self.override_steps = 0
        self.last_override = False

    @property
    def override_rate(self) -> float:
        return float(self.override_steps / max(self.total_steps, 1))

    def reset(self) -> None:
        self.ann.reset()
        self.total_steps = 0
        self.override_steps = 0
        self.last_override = False

    def _collect_obstacles(self, x: float, y: float, lidar_points_world: Optional[np.ndarray]):
        obs_pts_list = []
        if lidar_points_world is not None and len(lidar_points_world) > 0:
            lp = np.asarray(lidar_points_world, dtype=float)
            search_r = self.dwa.max_speed * self.dwa.predict_time + self.dwa.robot_radius + self.dwa.safety_margin + 1.5
            mask = (lp[:, 0] - x) ** 2 + (lp[:, 1] - y) ** 2 <= search_r ** 2
            if np.any(mask):
                obs_pts_list.append(lp[mask])

        if self.dwa.grid_map is not None:
            g_obs = self.dwa._extract_grid_obstacles(x, y)
            if len(g_obs) > 0:
                obs_pts_list.append(g_obs)

        if obs_pts_list:
            return np.vstack(obs_pts_list), np.empty((0, 4)), np.empty((0, 3))
        if self.dwa.obstacles is not None:
            rects, circles = self.dwa._extract_obs_geometry()
            return np.empty((0, 2)), rects, circles
        return np.empty((0, 2)), np.empty((0, 4)), np.empty((0, 3))

    def _dynamic_window(self) -> Tuple[float, float, float, float]:
        v_curr = (self.dwa.robot.v_l + self.dwa.robot.v_r) / 2.0
        w_curr = (self.dwa.robot.v_r - self.dwa.robot.v_l) / self.dwa.robot.L
        dw = (
            max(self.dwa.min_speed, v_curr - self.dwa.max_accel * self.dwa.dt),
            min(self.dwa.max_speed, v_curr + self.dwa.max_accel * self.dwa.dt),
            max(-self.dwa.max_yawrate, w_curr - self.dwa.max_dyawrate * self.dwa.dt),
            min(self.dwa.max_yawrate, w_curr + self.dwa.max_dyawrate * self.dwa.dt),
        )
        return dw

    def plan_with_lidar_detailed(
        self,
        goal: Tuple[float, float],
        pose: Optional[Tuple[float, float, float]] = None,
        lidar_points_world: Optional[np.ndarray] = None,
        global_path: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, Optional[np.ndarray], bool, bool]:
        """
        Returns (v_l, v_r, best_traj, is_safe, was_overridden).
        """
        if goal is None:
            return 0.0, 0.0, None, True, False

        if pose is not None:
            x, y, theta = float(pose[0]), float(pose[1]), float(pose[2])
        else:
            x, y, theta = float(self.dwa.robot.x), float(self.dwa.robot.y), float(self.dwa.robot.theta)

        target = self.dwa.select_lookahead_target((x, y, theta), goal, global_path)

        # Ego LiDAR points for ANN
        if lidar_points_world is not None and len(lidar_points_world) > 0:
            pts_ego = self.ann._world_points_to_ego(np.asarray(lidar_points_world, dtype=float), x, y, theta)
        else:
            pts_ego = self.ann._get_pts_ego(x, y, theta)

        # 1. ANN proposes strategic (v_ann, omega_ann) WITHOUT crude manual guard
        v_ann, w_ann, _ = self.ann.propose_twist(target, (x, y, theta), pts_ego, apply_guard=False)

        # 2. Fast-path DWA verification of ANN command
        v_min_dw, v_max_dw, w_min_dw, w_max_dw = self._dynamic_window()
        v_ann_dw = float(np.clip(v_ann, v_min_dw, v_max_dw))
        w_ann_dw = float(np.clip(w_ann, w_min_dw, w_max_dw))

        combined_obs, rects, circles = self._collect_obstacles(x, y, lidar_points_world)
        self.total_steps += 1

        if abs(v_ann_dw) > 1e-3 or abs(w_ann_dw) > 1e-3:
            traj_ann = self.dwa.generate_trajectory(x, y, theta, v_ann_dw, w_ann_dw)
            dist_cost_ann = self.dwa.calc_obstacle_cost(traj_ann, rects, circles, combined_obs)
            if dist_cost_ann > 0.0:
                self.last_override = False
                half_l = self.dwa.robot.L / 2.0
                v_l = v_ann_dw - w_ann_dw * half_l
                v_r = v_ann_dw + w_ann_dw * half_l
                return float(v_l), float(v_r), np.asarray(traj_ann, dtype=float), True, False

        # 3. ANN trajectory unsafe (or stationary) -> DWA Safety Shield searches safe trajectory closest to ANN
        self.override_steps += 1
        self.last_override = True

        v_samples = np.arange(v_min_dw, v_max_dw + 1e-9, self.dwa.v_sample_res)
        w_samples = np.arange(w_min_dw, w_max_dw + 1e-9, self.dwa.w_sample_res)

        best_score = -np.inf
        best_v = 0.0
        best_w = 0.0
        best_traj = None

        for v in v_samples:
            for w in w_samples:
                if abs(v) < 1e-3 and abs(w) < 1e-3:
                    continue
                traj = self.dwa.generate_trajectory(x, y, theta, v, w)
                dist_cost = self.dwa.calc_obstacle_cost(traj, rects, circles, combined_obs)
                if dist_cost <= 0.0:
                    continue

                goal_cost = self.dwa.calc_to_goal_cost(traj, target)
                vel_cost = abs(v) if v >= 0 else -0.5 * abs(v)
                ann_dev = (v - v_ann) ** 2 + 0.5 * (w - w_ann) ** 2
                score = (
                    self.dwa.alpha * goal_cost
                    + self.dwa.beta * dist_cost
                    + self.dwa.gamma * vel_cost
                    - self.k_ann_dev * ann_dev
                )
                if score > best_score:
                    best_score = score
                    best_v = float(v)
                    best_w = float(w)
                    best_traj = traj

        if best_traj is None:
            return 0.0, 0.0, None, False, True

        half_l = self.dwa.robot.L / 2.0
        v_l = best_v - best_w * half_l
        v_r = best_v + best_w * half_l
        return float(v_l), float(v_r), np.asarray(best_traj, dtype=float), True, True

    def plan_with_lidar(
        self,
        goal: Tuple[float, float],
        pose: Optional[Tuple[float, float, float]] = None,
        lidar_points_world: Optional[np.ndarray] = None,
        global_path: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, Optional[np.ndarray], bool]:
        v_l, v_r, traj, is_safe, _ = self.plan_with_lidar_detailed(
            goal=goal, pose=pose, lidar_points_world=lidar_points_world, global_path=global_path
        )
        return v_l, v_r, traj, is_safe

    def plan(self, goal, pose=None) -> Tuple[float, float]:
        if pose is not None:
            x, y, theta = float(pose[0]), float(pose[1]), float(pose[2])
        else:
            x, y, theta = float(self.dwa.robot.x), float(self.dwa.robot.y), float(self.dwa.robot.theta)
        pts_w = None
        if self.ann.lidar_func is not None and self.ann.lidar_obstacles is not None:
            pts_w = self.ann.lidar_func(
                x, y, theta + self.ann.lidar_offset_rad, self.ann.lidar_obstacles,
                max_range=self.ann.lidar_max_range,
                num_beams=self.ann.lidar_num_beams,
                noise_std=0.0,
                return_free=False,
            )
        v_l, v_r, _, _ = self.plan_with_lidar(goal=goal, pose=(x, y, theta), lidar_points_world=pts_w)
        return v_l, v_r

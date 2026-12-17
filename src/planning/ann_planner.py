"""
ANN_Planner inherited from Updated_Files_for_DRL/ann_planner.py.
Pure NumPy MLP inference (31 -> 128 -> 128 -> 2) compatible with both
teacher's plan(goal, pose) interface and AutonomousRobotSimulator's
plan_with_lidar(goal, pose, lidar_points_world, global_path) interface.
"""
import math
import os
from typing import Optional, Tuple
import numpy as np

from src.drl.state_action import StateActionCodec


class ANN_Planner:
    """
    Bộ điều khiển điều hướng dùng mạng nơ-ron (ANN) đã huấn luyện theo DRL,
    suy luận thuần NumPy và giữ giao diện tương thích với DWA_Planner.
    """

    def __init__(
        self,
        robot,
        weights_path: Optional[str] = "models/hybrid_ann_dwa_weights.npz",
        dt: float = 0.1,
        grid_map=None,
        lidar_func=None,
        lidar_obstacles=None,
        lidar_max_range: float = 12.0,
        lidar_num_beams: int = 180,
        lidar_offset_rad: float = 0.0,
        safety_margin: float = 0.4,
        max_speed: float = 1.5,
        omega_max: float = 1.5,
        num_lidar_sectors: int = 24,
        goal_norm_dist: float = 25.0,
        enable_safety_guard: bool = True,
        lookahead_distance: float = 2.5,
    ):
        self.robot = robot
        self.dt = float(dt)
        self.grid_map = grid_map
        self.lidar_func = lidar_func
        self.lidar_obstacles = lidar_obstacles
        self.lidar_max_range = float(lidar_max_range)
        self.lidar_num_beams = int(lidar_num_beams)
        self.lidar_offset_rad = float(lidar_offset_rad)
        self.safety_margin = float(safety_margin)
        self.max_speed = float(max_speed)
        self.omega_max = float(omega_max)
        self.enable_safety_guard = bool(enable_safety_guard)
        self.lookahead_distance = float(lookahead_distance)

        self.robot_radius = max(self.robot.robot_length, self.robot.robot_width) / 2.0
        self.codec = StateActionCodec(
            num_lidar_sectors=num_lidar_sectors,
            lidar_max_range=self.lidar_max_range,
            goal_norm_dist=goal_norm_dist,
            v_min=0.0,
            v_max=self.max_speed,
            omega_max=self.omega_max,
            include_prev_action=True,
        )

        self.w1 = None
        self.b1 = None
        self.w2 = None
        self.b2 = None
        self.w_mu = None
        self.b_mu = None
        self.weights_loaded = False

        if weights_path is not None and os.path.exists(weights_path):
            self.load_weights(weights_path)

        self.prev_action = np.zeros(2, dtype=np.float32)

    def load_weights(self, filepath: str) -> None:
        data = np.load(filepath)
        self.w1 = np.asarray(data["w1"], dtype=np.float32)
        self.b1 = np.asarray(data["b1"], dtype=np.float32)
        self.w2 = np.asarray(data["w2"], dtype=np.float32)
        self.b2 = np.asarray(data["b2"], dtype=np.float32)
        self.w_mu = np.asarray(data["w_mu"], dtype=np.float32)
        self.b_mu = np.asarray(data["b_mu"], dtype=np.float32)
        self.weights_loaded = True

    def sync_from_actor(self, actor) -> None:
        """Load weights directly from an in-memory ActorCriticNumPy instance."""
        self.w1 = actor.w1.copy()
        self.b1 = actor.b1.copy()
        self.w2 = actor.w2.copy()
        self.b2 = actor.b2.copy()
        self.w_mu = actor.w_mu.copy()
        self.b_mu = actor.b_mu.copy()
        self.weights_loaded = True

    def reset(self) -> None:
        self.prev_action = np.zeros(2, dtype=np.float32)

    def _forward_actor(self, state: np.ndarray) -> np.ndarray:
        if not self.weights_loaded:
            return np.zeros(2, dtype=np.float32)
        x = np.asarray(state, dtype=np.float32).reshape(1, -1)
        h1 = np.tanh(x @ self.w1 + self.b1)
        h2 = np.tanh(h1 @ self.w2 + self.b2)
        mu = np.tanh(h2 @ self.w_mu + self.b_mu)
        return np.clip(mu[0], -1.0, 1.0).astype(np.float32)

    @staticmethod
    def _world_points_to_ego(pts_world: np.ndarray, x: float, y: float, theta: float) -> np.ndarray:
        if pts_world is None or len(pts_world) == 0:
            return np.empty((0, 2), dtype=np.float32)
        dx = pts_world[:, 0] - x
        dy = pts_world[:, 1] - y
        c, s = math.cos(-theta), math.sin(-theta)
        return np.column_stack((c * dx - s * dy, s * dx + c * dy)).astype(np.float32)

    def _get_pts_ego(self, x: float, y: float, theta: float) -> np.ndarray:
        if self.lidar_func is not None and self.lidar_obstacles is not None:
            pts_w = self.lidar_func(
                x, y, theta + self.lidar_offset_rad, self.lidar_obstacles,
                max_range=self.lidar_max_range,
                num_beams=self.lidar_num_beams,
                noise_std=0.0,
                return_free=False,
            )
            if pts_w is not None and len(pts_w) > 0:
                return self._world_points_to_ego(pts_w, x, y, theta)

        if self.grid_map is not None:
            rows, cols = np.where(self.grid_map.log_odds > 0.5)
            if rows.size > 0:
                ox = self.grid_map.x_min + (cols + 0.5) * self.grid_map.res
                oy = self.grid_map.y_min + (rows + 0.5) * self.grid_map.res
                d2 = (ox - x) ** 2 + (oy - y) ** 2
                mask = d2 <= (self.lidar_max_range ** 2)
                if np.any(mask):
                    return self._world_points_to_ego(np.column_stack((ox[mask], oy[mask])), x, y, theta)

        return np.empty((0, 2), dtype=np.float32)

    def _apply_safety_guard(self, pts_ego: np.ndarray, v_cmd: float, omega_cmd: float) -> Tuple[float, float]:
        if not self.enable_safety_guard or pts_ego is None or len(pts_ego) == 0:
            return v_cmd, omega_cmd

        dists = np.hypot(pts_ego[:, 0], pts_ego[:, 1])
        angles = np.arctan2(pts_ego[:, 1], pts_ego[:, 0])

        front_mask = (np.abs(angles) <= math.radians(45.0)) & (dists > 1e-4)
        if not np.any(front_mask):
            return v_cmd, omega_cmd

        front_d = float(np.min(dists[front_mask]))
        stop_dist = self.robot_radius + self.safety_margin * 0.75
        slow_dist = stop_dist + 1.2

        if front_d <= stop_dist:
            left_mask = (angles > 0.0) & (angles <= math.radians(90.0))
            right_mask = (angles < 0.0) & (angles >= -math.radians(90.0))
            d_left = float(np.min(dists[left_mask])) if np.any(left_mask) else self.lidar_max_range
            d_right = float(np.min(dists[right_mask])) if np.any(right_mask) else self.lidar_max_range
            turn_dir = 1.0 if d_left >= d_right else -1.0
            return 0.0, turn_dir * min(self.omega_max, 1.0)

        if front_d < slow_dist:
            scale = (front_d - stop_dist) / max(slow_dist - stop_dist, 1e-6)
            v_cmd = max(0.0, v_cmd * float(np.clip(scale, 0.1, 1.0)))

        return v_cmd, omega_cmd

    def propose_twist(
        self,
        goal: Tuple[float, float],
        pose: Tuple[float, float, float],
        pts_ego: np.ndarray,
        apply_guard: bool = True,
    ) -> Tuple[float, float, np.ndarray]:
        """Compute (v_cmd, omega_cmd, raw_action) from ANN given ego LiDAR points."""
        rx, ry, rtheta = float(pose[0]), float(pose[1]), float(pose[2])
        dx = float(goal[0]) - rx
        dy = float(goal[1]) - ry
        dist_goal = math.hypot(dx, dy)
        if dist_goal < 1e-4:
            return 0.0, 0.0, np.zeros(2, dtype=np.float32)

        ang_goal = math.atan2(dy, dx)
        heading_err = (ang_goal - rtheta + math.pi) % (2.0 * math.pi) - math.pi

        v_curr = (float(self.robot.v_l) + float(self.robot.v_r)) / 2.0
        omega_curr = (float(self.robot.v_r) - float(self.robot.v_l)) / max(float(self.robot.L), 1e-6)

        obs_dict = {
            "pts_ego": pts_ego,
            "dist_goal": dist_goal,
            "heading_err": heading_err,
            "v": v_curr,
            "omega": omega_curr,
        }
        self.codec.v_max = float(self.max_speed)
        state = self.codec.encode_state(obs_dict, prev_action=self.prev_action)
        action = self._forward_actor(state)
        self.prev_action = action.copy()

        v_cmd, omega_cmd, _, _ = self.codec.decode_action(action, self.robot.L)
        if apply_guard:
            v_cmd, omega_cmd = self._apply_safety_guard(pts_ego, v_cmd, omega_cmd)
        return float(v_cmd), float(omega_cmd), action

    def plan(self, goal, pose=None) -> Tuple[float, float]:
        if goal is None:
            return 0.0, 0.0
        if pose is not None:
            rx, ry, rtheta = float(pose[0]), float(pose[1]), float(pose[2])
        else:
            rx, ry, rtheta = float(self.robot.x), float(self.robot.y), float(self.robot.theta)

        pts_ego = self._get_pts_ego(rx, ry, rtheta)
        v_cmd, omega_cmd, _ = self.propose_twist(goal, (rx, ry, rtheta), pts_ego, apply_guard=True)
        half_L = float(self.robot.L) / 2.0
        v_l = float(np.clip(v_cmd - half_L * omega_cmd, -self.max_speed, self.max_speed))
        v_r = float(np.clip(v_cmd + half_L * omega_cmd, -self.max_speed, self.max_speed))
        return v_l, v_r

    def _select_lookahead(self, pose: Tuple[float, float, float], goal: Tuple[float, float], global_path: Optional[np.ndarray]):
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
        if goal is None:
            return 0.0, 0.0, None, True
        if pose is not None:
            rx, ry, rtheta = float(pose[0]), float(pose[1]), float(pose[2])
        else:
            rx, ry, rtheta = float(self.robot.x), float(self.robot.y), float(self.robot.theta)

        target = self._select_lookahead((rx, ry, rtheta), goal, global_path)
        if lidar_points_world is not None and len(lidar_points_world) > 0:
            pts_ego = self._world_points_to_ego(np.asarray(lidar_points_world, dtype=float), rx, ry, rtheta)
        else:
            pts_ego = self._get_pts_ego(rx, ry, rtheta)

        v_cmd, omega_cmd, _ = self.propose_twist(target, (rx, ry, rtheta), pts_ego, apply_guard=True)
        half_L = float(self.robot.L) / 2.0
        v_l = float(np.clip(v_cmd - half_L * omega_cmd, -self.max_speed, self.max_speed))
        v_r = float(np.clip(v_cmd + half_L * omega_cmd, -self.max_speed, self.max_speed))

        # Rollout short preview trajectory for visualization
        traj = []
        px, py, pth = rx, ry, rtheta
        steps = max(1, int(round(1.5 / self.dt)))
        for _ in range(steps):
            px += v_cmd * math.cos(pth) * self.dt
            py += v_cmd * math.sin(pth) * self.dt
            pth = (pth + omega_cmd * self.dt + math.pi) % (2.0 * math.pi) - math.pi
            traj.append((px, py, pth))

        return v_l, v_r, np.asarray(traj, dtype=float), True

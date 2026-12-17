"""
StateActionCodec inherited from Updated_Files_for_DRL/state_action.py.
Adds encode_action() helper for DWA warm-start / imitation learning.
"""
import math
import numpy as np


class StateActionCodec:
    """
    Chuẩn hóa observation từ môi trường/GUI thành vector state cố định
    và giải mã action liên tục [-1, 1]^2 sang (v_l, v_r) cho Differential_Robot.
    """

    def __init__(
        self,
        num_lidar_sectors=24,
        lidar_max_range=12.0,
        goal_norm_dist=20.0,
        v_min=0.0,
        v_max=1.5,
        omega_max=1.5,
        include_prev_action=True,
    ):
        self.num_sectors = int(num_lidar_sectors)
        self.lidar_max_range = float(lidar_max_range)
        self.goal_norm_dist = float(goal_norm_dist)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.omega_max = float(omega_max)
        self.include_prev_action = bool(include_prev_action)

        self.sector_edges = np.linspace(-math.pi, math.pi, self.num_sectors + 1)

    @property
    def state_dim(self):
        base_dim = self.num_sectors + 3 + 2  # 24 lidar + (d_norm, sin_err, cos_err) + (v_norm, w_norm)
        return base_dim + (2 if self.include_prev_action else 0)

    @property
    def action_dim(self):
        return 2

    def compress_lidar_ego(self, pts_ego):
        """
        Nén đám mây điểm (N, 2) trong hệ tọa độ robot thành vector độ dài num_sectors
        giá trị chuẩn hóa trong [0.0, 1.0].
        """
        sector_dists = np.full(self.num_sectors, self.lidar_max_range, dtype=np.float32)

        if pts_ego is not None and len(pts_ego) > 0:
            pts = np.asarray(pts_ego, dtype=np.float32)
            dists = np.hypot(pts[:, 0], pts[:, 1])
            valid = (dists > 1e-4) & (dists <= self.lidar_max_range)
            if np.any(valid):
                pts_v = pts[valid]
                dists_v = dists[valid]
                angles = np.arctan2(pts_v[:, 1], pts_v[:, 0])

                norm_ang = (angles + math.pi) / (2.0 * math.pi)
                idx = np.clip((norm_ang * self.num_sectors).astype(np.int32), 0, self.num_sectors - 1)

                for k in range(self.num_sectors):
                    in_sec = dists_v[idx == k]
                    if in_sec.size > 0:
                        sector_dists[k] = float(np.min(in_sec))

        return np.clip(sector_dists / self.lidar_max_range, 0.0, 1.0).astype(np.float32)

    def encode_state(self, obs_dict, prev_action=None):
        """
        obs_dict: dict gồm {'pts_ego', 'dist_goal', 'heading_err', 'v', 'omega'}
        Trả về np.ndarray shape (state_dim,), dtype float32.
        """
        lidar_feat = self.compress_lidar_ego(obs_dict.get("pts_ego"))

        dist_goal = float(obs_dict.get("dist_goal", 0.0))
        heading_err = float(obs_dict.get("heading_err", 0.0))
        v = float(obs_dict.get("v", 0.0))
        omega = float(obs_dict.get("omega", 0.0))

        d_norm = float(np.clip(dist_goal / max(self.goal_norm_dist, 1e-6), 0.0, 1.0))
        sin_h = float(math.sin(heading_err))
        cos_h = float(math.cos(heading_err))

        v_denom = max(abs(self.v_max), abs(self.v_min), 1e-6)
        v_norm = float(np.clip(v / v_denom, -1.0, 1.0))
        w_norm = float(np.clip(omega / max(self.omega_max, 1e-6), -1.0, 1.0))

        parts = [
            lidar_feat,
            np.array([d_norm, sin_h, cos_h, v_norm, w_norm], dtype=np.float32),
        ]

        if self.include_prev_action:
            if prev_action is None:
                pa = np.zeros(2, dtype=np.float32)
            else:
                pa = np.clip(np.asarray(prev_action, dtype=np.float32), -1.0, 1.0)
            parts.append(pa)

        return np.concatenate(parts, axis=0)

    def decode_action(self, action, wheel_base_L):
        """
        Chuyển action (2 phần tử trong khoảng [-1, 1]) -> (v_cmd, omega_cmd, v_l, v_r).
        """
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        a_v = float(a[0])
        a_w = float(a[1])

        v_cmd = self.v_min + 0.5 * (a_v + 1.0) * (self.v_max - self.v_min)
        v_cmd = float(np.clip(v_cmd, self.v_min, self.v_max))

        omega_cmd = float(np.clip(a_w * self.omega_max, -self.omega_max, self.omega_max))

        half_L = float(wheel_base_L) / 2.0
        v_l = v_cmd - half_L * omega_cmd
        v_r = v_cmd + half_L * omega_cmd
        return v_cmd, omega_cmd, float(v_l), float(v_r)

    def encode_action(self, v_cmd, omega_cmd):
        """
        Inverse of decode_action: map physical (v_cmd, omega_cmd) -> normalized action in [-1, 1]^2.
        Used for DWA Behavior-Cloning warm-start.
        """
        v_span = max(self.v_max - self.v_min, 1e-6)
        a_v = 2.0 * (float(v_cmd) - self.v_min) / v_span - 1.0
        a_w = float(omega_cmd) / max(self.omega_max, 1e-6)
        return np.clip(np.array([a_v, a_w], dtype=np.float32), -1.0, 1.0)

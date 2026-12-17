"""
NavigationReward inherited from Updated_Files_for_DRL/reward_fn.py.
Adds optional DWA safety-shield override penalty (k_override) and FastNavigationReward.
"""
import math
import numpy as np


class NavigationReward:
    """
    Hàm thưởng đa mục tiêu cho bài toán điều hướng robot vi sai:
    - Tiến gần đích & đạt đích
    - Tránh vật cản sớm theo khoảng cách LiDAR gần nhất
    - Làm mượt hành động điều khiển (giảm giật giữa các bước)
    - Phạt can thiệp DWA (trong chế độ Hybrid Shield) để ANN tự học né an toàn
    - Phạt va chạm hoặc quá số bước tối đa
    """

    def __init__(
        self,
        k_progress=3.0,
        k_heading=0.25,
        step_penalty=0.03,
        warn_dist=2.2,
        k_obs=1.5,
        k_smooth=0.05,
        k_override=0.35,
        goal_reward=50.0,
        time_bonus_max=10.0,
        collision_penalty=-40.0,
        timeout_penalty=-10.0,
    ):
        self.k_progress = float(k_progress)
        self.k_heading = float(k_heading)
        self.step_penalty = float(step_penalty)
        self.warn_dist = float(warn_dist)
        self.k_obs = float(k_obs)
        self.k_smooth = float(k_smooth)
        self.k_override = float(k_override)
        self.goal_reward = float(goal_reward)
        self.time_bonus_max = float(time_bonus_max)
        self.collision_penalty = float(collision_penalty)
        self.timeout_penalty = float(timeout_penalty)

    def compute(
        self,
        prev_dist,
        curr_dist,
        heading_err,
        min_lidar_dist,
        action,
        prev_action,
        reached,
        collided,
        timeout,
        step_idx=0,
        max_steps=400,
        dwa_override=False,
    ):
        a = np.asarray(action, dtype=np.float32)
        pa = np.asarray(prev_action, dtype=np.float32)

        progress = (prev_dist - curr_dist) if prev_dist is not None else 0.0
        r_progress = self.k_progress * float(progress)
        r_heading = self.k_heading * float(math.cos(heading_err))

        r_obs = 0.0
        if min_lidar_dist < self.warn_dist:
            ratio = np.clip((self.warn_dist - min_lidar_dist) / max(self.warn_dist, 1e-6), 0.0, 1.0)
            r_obs = -self.k_obs * float(ratio ** 2)

        r_smooth = -self.k_smooth * float(np.sum((a - pa) ** 2))
        r_step = -self.step_penalty
        r_override = -self.k_override if dwa_override else 0.0

        total_reward = r_progress + r_heading + r_obs + r_smooth + r_step + r_override

        if collided:
            total_reward += self.collision_penalty
        elif reached:
            time_bonus = self.time_bonus_max * max(0.0, 1.0 - float(step_idx) / max(max_steps, 1))
            total_reward += self.goal_reward + time_bonus
        elif timeout:
            total_reward += self.timeout_penalty

        breakdown = {
            "r_progress": r_progress,
            "r_heading": r_heading,
            "r_obs": r_obs,
            "r_smooth": r_smooth,
            "r_step": r_step,
            "r_override": r_override,
            "total": float(total_reward),
        }
        return float(total_reward), breakdown


class FastNavigationReward(NavigationReward):
    """
    Hàm thưởng ưu tiên thời gian tới đích (nhanh & sớm),
    tương ứng tùy chọn 'Ưu tiên thời gian tới đích (reward_fn_fast)'.
    """

    def __init__(self):
        super().__init__(
            k_progress=4.5,
            k_heading=0.30,
            step_penalty=0.08,
            warn_dist=2.0,
            k_obs=1.2,
            k_smooth=0.02,
            k_override=0.35,
            goal_reward=65.0,
            time_bonus_max=20.0,
            collision_penalty=-40.0,
            timeout_penalty=-15.0,
        )

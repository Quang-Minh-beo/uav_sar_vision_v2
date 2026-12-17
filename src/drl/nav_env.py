"""
NavEnv: Gymnasium-style 2D Navigation Environment for PPO / Hybrid ANN+DWA training.
Built on top of teacher's Differential_Robot, WorldEnvironment, DynamicObstacle,
simulate_lidar, and check_full_body_collision.
"""
import math
from typing import List, Optional, Tuple
import numpy as np
import matplotlib.patches as patches

from src.teacher_base.Robot import Differential_Robot
from src.teacher_base.Obstacle import DynamicObstacle
from src.teacher_base.lidar import simulate_lidar
from src.control.collision import check_full_body_collision
from src.integration.world import WorldEnvironment


class _DynamicObsWrapper:
    """Thin wrapper matching train_ppo_numpy.py's d.step(dt) call."""

    def __init__(self, dyn_obs: DynamicObstacle, bounds: Tuple[float, float, float, float]):
        self.dyn_obs = dyn_obs
        self.bounds = bounds

    def step(self, dt: float) -> None:
        self.dyn_obs.update(dt)
        x_min, x_max, y_min, y_max = self.bounds
        margin = 1.5
        p = self.dyn_obs.patch
        if isinstance(p, patches.Circle):
            cx, cy = p.center
            r = p.radius
            if cx - r <= x_min + margin or cx + r >= x_max - margin:
                self.dyn_obs.velocity[0] *= -1.0
            if cy - r <= y_min + margin or cy + r >= y_max - margin:
                self.dyn_obs.velocity[1] *= -1.0
        elif isinstance(p, patches.Rectangle):
            x, y = p.get_xy()
            w, h = p.get_width(), p.get_height()
            if x <= x_min + margin or x + w >= x_max - margin:
                self.dyn_obs.velocity[0] *= -1.0
            if y <= y_min + margin or y + h >= y_max - margin:
                self.dyn_obs.velocity[1] *= -1.0


class NavEnv:
    """2D Differential-Drive Navigation Environment compatible with train_ppo_numpy.py."""

    def __init__(
        self,
        dt: float = 0.1,
        L: float = 1.0,
        max_steps: int = 350,
        num_random_boxes: int = 4,
        num_dynamic_obs: int = 2,
        randomize_layout: bool = True,
        seed: int = 42,
        goal_tolerance: float = 0.55,
        lidar_max_range: float = 12.0,
        lidar_num_beams: int = 90,
        lidar_noise: float = 0.02,
        bounds: Tuple[float, float, float, float] = (-20.0, 20.0, -20.0, 20.0),
    ):
        self.dt = float(dt)
        self.L = float(L)
        self.max_steps = int(max_steps)
        self.num_random_boxes = int(num_random_boxes)
        self.num_dynamic_obs = int(num_dynamic_obs)
        self.randomize_layout = bool(randomize_layout)
        self.rng = np.random.default_rng(seed)

        self.goal_tolerance = float(goal_tolerance)
        self.lidar_max_range = float(lidar_max_range)
        self.lidar_num_beams = int(lidar_num_beams)
        self.lidar_noise = float(lidar_noise)
        self.bounds = bounds

        self.robot = Differential_Robot(
            L=self.L, robot_length=2.0, robot_width=1.0,
            wheel_length=0.5, wheel_width=0.5,
        )
        self.robot_radius = float(math.hypot(self.robot.robot_length / 2.0, self.robot.robot_width / 2.0))
        self.world = WorldEnvironment(bounds=self.bounds)
        self.dynamic_obs: List[_DynamicObsWrapper] = []

        self.goal = (8.0, 0.0)
        self.steps = 0
        self.prev_dist = 8.0
        self.prev_action = np.zeros(2, dtype=np.float32)

        # Optionally attached by train_loop
        self.codec = None
        self.reward_fn = None

    def _get_all_lidar_obstacles(self):
        dyn_patches = [d.dyn_obs.patch for d in self.dynamic_obs]
        return list(self.world.static_obstacles.obs) + dyn_patches + self.world.walls

    def _world_to_ego(self, pts_w: Optional[np.ndarray]) -> np.ndarray:
        if pts_w is None or len(pts_w) == 0:
            return np.empty((0, 2), dtype=np.float32)
        dx = pts_w[:, 0] - self.robot.x
        dy = pts_w[:, 1] - self.robot.y
        c, s = math.cos(-self.robot.theta), math.sin(-self.robot.theta)
        return np.column_stack((c * dx - s * dy, s * dx + c * dy)).astype(np.float32)

    def _check_collision(self, pts_ego: np.ndarray) -> Tuple[bool, float]:
        if pts_ego is not None and len(pts_ego) > 0:
            min_d = float(np.min(np.hypot(pts_ego[:, 0], pts_ego[:, 1])))
        else:
            min_d = self.lidar_max_range
        collided = check_full_body_collision(
            self.robot,
            self._get_all_lidar_obstacles(),
            pose=(self.robot.x, self.robot.y, self.robot.theta),
            world_bounds=self.bounds,
        )
        return bool(collided), min_d

    def _is_point_clear(self, x: float, y: float, clearance: float = 1.6) -> bool:
        x_min, x_max, y_min, y_max = self.bounds
        if not (x_min + 2.0 <= x <= x_max - 2.0 and y_min + 2.0 <= y <= y_max - 2.0):
            return False
        for ob in self._get_all_lidar_obstacles():
            if isinstance(ob, patches.Rectangle):
                b = ob.get_bbox()
                if (b.xmin - clearance <= x <= b.xmax + clearance) and (b.ymin - clearance <= y <= b.ymax + clearance):
                    return False
            elif isinstance(ob, patches.Circle):
                if math.hypot(x - ob.center[0], y - ob.center[1]) <= ob.radius + clearance:
                    return False
        return True

    def reset(self):
        self.robot.reset()
        self.world.clear()
        self.dynamic_obs.clear()
        self.steps = 0
        self.prev_action = np.zeros(2, dtype=np.float32)

        if self.randomize_layout:
            # 1. Sample start pose near center
            self.robot.x = float(self.rng.uniform(-3.0, 3.0))
            self.robot.y = float(self.rng.uniform(-3.0, 3.0))
            self.robot.theta = float(self.rng.uniform(-math.pi, math.pi))

            # 2. Spawn static boxes away from start pose
            for _ in range(self.num_random_boxes):
                for _attempt in range(30):
                    w = float(self.rng.uniform(2.0, 4.5))
                    h = float(self.rng.uniform(2.0, 4.5))
                    bx = float(self.rng.uniform(-15.0, 15.0 - w))
                    by = float(self.rng.uniform(-15.0, 15.0 - h))
                    cx, cy = bx + w * 0.5, by + h * 0.5
                    if math.hypot(cx - self.robot.x, cy - self.robot.y) > max(w, h) * 0.5 + 2.8:
                        self.world.static_obstacles.add(patches.Rectangle((bx, by), w, h, color="gray"))
                        break

            # 3. Spawn dynamic obstacles
            for _ in range(self.num_dynamic_obs):
                for _attempt in range(30):
                    r = float(self.rng.uniform(0.9, 1.4))
                    cx = float(self.rng.uniform(-14.0, 14.0))
                    cy = float(self.rng.uniform(-14.0, 14.0))
                    if math.hypot(cx - self.robot.x, cy - self.robot.y) > r + 3.5:
                        vx = float(self.rng.uniform(-0.8, 0.8))
                        vy = float(self.rng.uniform(-0.8, 0.8))
                        if math.hypot(vx, vy) < 0.3:
                            vx = 0.6
                        dyn = DynamicObstacle(patches.Circle((cx, cy), r, color="orange"), (vx, vy))
                        self.dynamic_obs.append(_DynamicObsWrapper(dyn, self.bounds))
                        break

            # 4. Sample reachable goal
            goal_found = False
            for _ in range(80):
                dist = float(self.rng.uniform(6.0, 16.0))
                ang = float(self.rng.uniform(-math.pi, math.pi))
                gx = self.robot.x + dist * math.cos(ang)
                gy = self.robot.y + dist * math.sin(ang)
                if self._is_point_clear(gx, gy, clearance=1.6):
                    self.goal = (float(gx), float(gy))
                    goal_found = True
                    break
            if not goal_found:
                self.goal = (8.0, 0.0)
        else:
            # Fixed teacher default layout with deterministic/varied goal
            self.world.load_scenario("teacher_default")
            self.robot.x, self.robot.y, self.robot.theta = 0.0, 0.0, 0.0
            for _ in range(self.num_dynamic_obs):
                dyn = DynamicObstacle(patches.Circle((4.5, -3.5), 1.2, color="orange"), (0.0, 0.6))
                self.dynamic_obs.append(_DynamicObsWrapper(dyn, self.bounds))
            for _ in range(50):
                gx = float(self.rng.uniform(-14.0, 14.0))
                gy = float(self.rng.uniform(-14.0, 14.0))
                if math.hypot(gx, gy) >= 6.0 and self._is_point_clear(gx, gy, clearance=1.6):
                    self.goal = (gx, gy)
                    break

        self.prev_dist = float(math.hypot(self.goal[0] - self.robot.x, self.goal[1] - self.robot.y))

        pts_w = simulate_lidar(
            self.robot.x,
            self.robot.y,
            self.robot.theta,
            self._get_all_lidar_obstacles(),
            max_range=self.lidar_max_range,
            num_beams=self.lidar_num_beams,
            noise_std=self.lidar_noise,
            return_free=False,
        )
        pts_ego = self._world_to_ego(pts_w)
        dx = self.goal[0] - self.robot.x
        dy = self.goal[1] - self.robot.y
        heading_err = float((math.atan2(dy, dx) - self.robot.theta + math.pi) % (2.0 * math.pi) - math.pi)
        return {
            "pts_ego": pts_ego,
            "dist_goal": self.prev_dist,
            "heading_err": heading_err,
            "v": 0.0,
            "omega": 0.0,
        }

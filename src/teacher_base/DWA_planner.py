# DWA_planner.py
import numpy as np
from matplotlib import patches


class DWA_Planner:
    def __init__(self, robot, obstacles=None, dt=0.1, predict_time=2.0,
                 grid_map=None, safety_margin=0.4):
        self.robot = robot
        self.obstacles = obstacles
        self.grid_map = grid_map
        self.dt = dt
        self.predict_time = predict_time
        self.safety_margin = float(safety_margin)

        # Robot constraints
        self.max_speed = 2.0           # max linear velocity (m/s)
        self.min_speed = -1.0          # min linear velocity (backwards)
        self.max_yawrate = 20.0        # max angular velocity (rad/s)
        self.max_accel = 0.5           # max linear acceleration (m/s^2)
        self.max_dyawrate = 5.0        # max angular acceleration (rad/s^2)

        # Sampling resolution
        self.v_sample_res = 0.1
        self.w_sample_res = 0.1

        # Robot footprint radius
        self.robot_radius = max(self.robot.robot_length, self.robot.robot_width) / 2.0

        # Weights for evaluation function
        self.alpha = 0.5    # heading / goal weight
        self.beta = 0.001   # obstacle distance weight
        self.gamma = 0.05   # velocity weight

    def _extract_grid_obstacles(self, x, y):
        """Lấy tọa độ (x, y) các ô vật cản từ OccupancyGridMap trong vùng lân cận robot."""
        if self.grid_map is None:
            return np.empty((0, 2))

        rows, cols = np.where(self.grid_map.log_odds > 0.5)
        if rows.size == 0:
            return np.empty((0, 2))

        ox = self.grid_map.x_min + (cols + 0.5) * self.grid_map.res
        oy = self.grid_map.y_min + (rows + 0.5) * self.grid_map.res

        search_r = self.max_speed * self.predict_time + self.robot_radius + self.safety_margin + 1.5
        mask = (ox - x) ** 2 + (oy - y) ** 2 <= search_r ** 2
        if not np.any(mask):
            return np.empty((0, 2))

        return np.column_stack((ox[mask], oy[mask]))

    def _extract_obs_geometry(self):
        if self.obstacles is None:
            return np.empty((0, 4)), np.empty((0, 3))
        obs_list = self.obstacles.obs if hasattr(self.obstacles, "obs") else list(self.obstacles)
        rects, circles = [], []
        for ob in obs_list:
            if isinstance(ob, patches.Rectangle):
                b = ob.get_bbox()
                rects.append([b.xmin, b.ymin, b.xmax, b.ymax])
            elif isinstance(ob, patches.Circle):
                circles.append([ob.center[0], ob.center[1], ob.radius])
        return (
            np.array(rects, dtype=float) if rects else np.empty((0, 4)),
            np.array(circles, dtype=float) if circles else np.empty((0, 3)),
        )

    def plan(self, goal, pose=None):
        if pose is not None:
            x, y, theta = pose
        else:
            x, y, theta = self.robot.x, self.robot.y, self.robot.theta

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

        v_samples = np.arange(dw[0], dw[1] + self.v_sample_res, self.v_sample_res)
        w_samples = np.arange(dw[2], dw[3] + self.w_sample_res, self.w_sample_res)

        if self.grid_map is not None:
            grid_obs = self._extract_grid_obstacles(x, y)
            rects, circles = np.empty((0, 4)), np.empty((0, 3))
        else:
            grid_obs = np.empty((0, 2))
            rects, circles = self._extract_obs_geometry()

        best_score = -np.inf
        best_v = 0.0
        best_w = 0.0

        for v in v_samples:
            for w in w_samples:
                traj = self.generate_trajectory(x, y, theta, v, w)

                dist_cost = self.calc_obstacle_cost(traj, rects, circles, grid_obs)
                if dist_cost == 0.0:
                    continue

                to_goal_cost = self.calc_to_goal_cost(traj, goal)
                speed_cost = v

                score = self.alpha * to_goal_cost + self.beta * dist_cost + self.gamma * speed_cost

                if score > best_score:
                    best_score = score
                    best_v = v
                    best_w = w

        v_l = best_v - (self.robot.L / 2.0) * best_w
        v_r = best_v + (self.robot.L / 2.0) * best_w

        v_l = np.clip(v_l, -self.max_speed, self.max_speed)
        v_r = np.clip(v_r, -self.max_speed, self.max_speed)

        return v_l, v_r

    def generate_trajectory(self, x_init, y_init, theta_init, v, w):
        traj = []
        x, y, theta = x_init, y_init, theta_init
        time = 0.0
        while time <= self.predict_time:
            traj.append((x, y, theta))
            x += v * np.cos(theta) * self.dt
            y += v * np.sin(theta) * self.dt
            theta = self.normalize_angle(theta + w * self.dt)
            time += self.dt
        return traj

    def calc_to_goal_cost(self, traj, goal):
        x_goal, y_goal = goal
        x_end, y_end, _ = traj[-1]
        dist = np.hypot(x_goal - x_end, y_goal - y_end)
        return 1.0 / (dist + 1e-6)

    def calc_obstacle_cost(self, traj, rects, circles, grid_obs):
        pts = np.array([(p[0], p[1]) for p in traj[::2]], dtype=float)
        px = pts[:, 0:1]
        py = pts[:, 1:2]
        min_dist = float('inf')
        safety_radius = self.robot_radius + self.safety_margin

        if len(grid_obs) > 0:
            d_grid = np.hypot(px - grid_obs[:, 0], py - grid_obs[:, 1]).min()
            if d_grid < safety_radius:
                return 0.0
            min_dist = min(min_dist, d_grid)

        if len(rects) > 0:
            cx = np.clip(px, rects[:, 0], rects[:, 2])
            cy = np.clip(py, rects[:, 1], rects[:, 3])
            d_rect = np.hypot(px - cx, py - cy).min()
            if d_rect < safety_radius:
                return 0.0
            min_dist = min(min_dist, d_rect)

        if len(circles) > 0:
            d_circ = (np.hypot(px - circles[:, 0], py - circles[:, 1]) - circles[:, 2]).min()
            if d_circ < safety_radius:
                return 0.0
            min_dist = min(min_dist, d_circ)

        return min_dist if np.isfinite(min_dist) else self.robot_radius * 3.0

    def normalize_angle(self, angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi
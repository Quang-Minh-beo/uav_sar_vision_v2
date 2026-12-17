# OccupancyGrid.py
import numpy as np


class OccupancyGridMap:
    def __init__(self, x_min=-20.0, x_max=20.0, y_min=-20.0, y_max=20.0, resolution=0.2):
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.res = float(resolution)

        self.width = int(np.ceil((self.x_max - self.x_min) / self.res))
        self.height = int(np.ceil((self.y_max - self.y_min) / self.res))

        # Lưu bản đồ dưới dạng Log-Odds (0.0 tương ứng xác suất 0.5 - chưa biết)
        self.log_odds = np.zeros((self.height, self.width), dtype=np.float32)

        # Tham số cập nhật Log-Odds mặc định (chế độ Mềm)
        self.l_occ = 0.85
        self.l_free = -0.25
        self.l_min = -4.0
        self.l_max = 8.0

        # Chế độ tường: "soft" (Mềm) hoặc "lock" (Khóa cứng)
        self.wall_mode = "soft"
        self.lock_threshold = 3.0

    def set_wall_mode(self, mode):
        """Chuyển đổi giữa 2 chế độ tường: 'soft' (Mềm) và 'lock' (Khóa cứng)."""
        if mode == "lock":
            self.wall_mode = "lock"
            self.l_free = -0.4
            self.l_max = 4.0
        else:
            self.wall_mode = "soft"
            self.l_free = -0.25
            self.l_max = 8.0

    def world_to_grid(self, x, y):
        col = int(np.floor((x - self.x_min) / self.res))
        row = int(np.floor((y - self.y_min) / self.res))
        return row, col

    def is_inside(self, row, col):
        return 0 <= row < self.height and 0 <= col < self.width

    def _bresenham(self, r0, c0, r1, c1):
        cells = []
        dr = abs(r1 - r0)
        dc = abs(c1 - c0)
        sr = 1 if r0 < r1 else -1
        sc = 1 if c0 < c1 else -1
        err = dr - dc

        r, c = r0, c0
        while True:
            cells.append((r, c))
            if r == r1 and c == c1:
                break
            e2 = 2 * err
            if e2 > -dc:
                err -= dc
                r += sr
            if e2 < dr:
                err += dr
                c += sc
        return cells

    def update(self, robot_x, robot_y, hit_points_world, free_points_world=None):
        r0, c0 = self.world_to_grid(robot_x, robot_y)
        if not self.is_inside(r0, c0):
            return

        h, w = self.height, self.width
        log_odds = self.log_odds
        l_free = self.l_free
        l_occ = self.l_occ
        lock_walls = (self.wall_mode == "lock")
        lock_th = self.lock_threshold

        if hit_points_world is not None and len(hit_points_world) > 0:
            for hx, hy in hit_points_world:
                r1, c1 = self.world_to_grid(hx, hy)
                ray_cells = self._bresenham(r0, c0, r1, c1)
                for r, c in ray_cells[:-1]:
                    if 0 <= r < h and 0 <= c < w:
                        if not lock_walls or log_odds[r, c] < lock_th:
                            log_odds[r, c] += l_free
                if 0 <= r1 < h and 0 <= c1 < w:
                    log_odds[r1, c1] += l_occ

        if free_points_world is not None and len(free_points_world) > 0:
            for fx, fy in free_points_world:
                r1, c1 = self.world_to_grid(fx, fy)
                ray_cells = self._bresenham(r0, c0, r1, c1)
                for r, c in ray_cells:
                    if 0 <= r < h and 0 <= c < w:
                        if not lock_walls or log_odds[r, c] < lock_th:
                            log_odds[r, c] += l_free

        np.clip(log_odds, self.l_min, self.l_max, out=log_odds)

    def get_probability_map(self):
        return 1.0 - (1.0 / (1.0 + np.exp(self.log_odds)))

    def load_from_npz(self, filepath):
        data = np.load(filepath)
        prob_map = np.asarray(data["grid"], dtype=np.float32)

        if "resolution" in data:
            self.res = float(data["resolution"])
        if "bounds" in data:
            bounds = data["bounds"]
            self.x_min, self.x_max, self.y_min, self.y_max = (
                float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3])
            )

        self.height, self.width = prob_map.shape
        p_clipped = np.clip(prob_map, 1e-5, 1.0 - 1e-5)
        self.log_odds = np.log(p_clipped / (1.0 - p_clipped)).astype(np.float32)
        np.clip(self.log_odds, self.l_min, self.l_max, out=self.log_odds)

    def reset(self):
        self.log_odds.fill(0.0)
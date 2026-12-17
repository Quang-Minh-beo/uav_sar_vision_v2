# lidar.py
import numpy as np
import matplotlib.patches as patches


def _as_iterable(obstacles):
    if hasattr(obstacles, "obs"):
        return list(obstacles.obs)
    if isinstance(obstacles, (list, tuple, set)):
        return list(obstacles)
    if hasattr(obstacles, "items"):
        return [v for _, v in obstacles.items()]
    return []


def _raycast_scan(x, y, theta, obstacles,
                  max_range=15.0, num_beams=180,
                  steps_per_ray=60, noise_std=0.05,
                  return_free=False):
    obs_list = _as_iterable(obstacles)
    angles = theta + np.linspace(-np.pi, np.pi, num_beams, endpoint=False)
    cos_a = np.cos(angles)[:, None]  # (B, 1)
    sin_a = np.sin(angles)[:, None]  # (B, 1)
    r_seq = np.linspace(0, max_range, steps_per_ray)[None, :]  # (1, S)

    # Tính toàn bộ tọa độ các điểm trên mọi tia cùng lúc: (B, S)
    tx = x + r_seq * cos_a
    ty = y + r_seq * sin_a

    hit_mask = np.zeros((num_beams, steps_per_ray), dtype=bool)

    for ob in obs_list:
        if isinstance(ob, patches.Rectangle):
            b = ob.get_bbox()
            hit_mask |= (tx >= b.xmin) & (tx <= b.xmax) & (ty >= b.ymin) & (ty <= b.ymax)
        elif isinstance(ob, patches.Circle):
            dx = tx - ob.center[0]
            dy = ty - ob.center[1]
            hit_mask |= (dx * dx + dy * dy) <= (ob.radius * ob.radius)

    any_hit = hit_mask.any(axis=1)
    first_hit_idx = hit_mask.argmax(axis=1)

    # Các điểm chạm vật cản
    hit_beams = np.where(any_hit)[0]
    if hit_beams.size > 0:
        hx = tx[hit_beams, first_hit_idx[hit_beams]]
        hy = ty[hit_beams, first_hit_idx[hit_beams]]
        if noise_std > 0:
            hx = hx + np.random.normal(0, noise_std, size=hx.shape)
            hy = hy + np.random.normal(0, noise_std, size=hy.shape)
        hit_arr = np.column_stack((hx, hy))
    else:
        hit_arr = np.empty((0, 2))

    if not return_free:
        return hit_arr

    # Các tia không chạm gì -> lấy điểm cuối max_range
    free_beams = np.where(~any_hit)[0]
    if free_beams.size > 0:
        fx = x + max_range * cos_a[free_beams, 0]
        fy = y + max_range * sin_a[free_beams, 0]
        free_arr = np.column_stack((fx, fy))
    else:
        free_arr = np.empty((0, 2))

    return hit_arr, free_arr


def simulate_lidar(x, y, theta, obstacles,
                   max_range=15.0, num_beams=180,
                   steps_per_ray=60, noise_std=0.05,
                   return_free=False):
    return _raycast_scan(
        x, y, theta, obstacles,
        max_range, num_beams, steps_per_ray, noise_std,
        return_free=return_free
    )


def check_collision_lidar(x, y, theta, obstacles,
                          safety_front=0.8, safety_side=0.3,
                          num_beams=36):
    obs_list = _as_iterable(obstacles)
    if len(obs_list) == 0:
        return False

    angles = np.linspace(-np.pi, np.pi, num_beams, endpoint=False)

    def range_scale(ang):
        ang = abs(((ang + np.pi) % (2 * np.pi)) - np.pi)
        if ang <= np.pi / 2:
            return safety_front - (safety_front - safety_side) * (ang / (np.pi / 2))
        else:
            return safety_side * 0.5

    for ang in angles:
        max_r = range_scale(ang)
        c, s = np.cos(theta + ang), np.sin(theta + ang)

        for r in np.linspace(0, max_r, 25):
            tx = x + r * c
            ty = y + r * s
            for ob in obs_list:
                if isinstance(ob, patches.Rectangle):
                    if ob.get_bbox().contains(tx, ty):
                        return True
                elif isinstance(ob, patches.Circle):
                    dx, dy = tx - ob.center[0], ty - ob.center[1]
                    if dx * dx + dy * dy <= ob.radius * ob.radius:
                        return True
    return False


class Lidar:
    def __init__(self, max_range=15.0, num_beams=180,
                 steps_per_ray=60, noise_std=0.05):
        self.max_range = float(max_range)
        self.num_beams = int(num_beams)
        self.steps_per_ray = int(steps_per_ray)
        self.noise_std = float(noise_std)

    def scan(self, x, y, theta, obstacles, return_free=False):
        return _raycast_scan(
            x, y, theta, obstacles,
            self.max_range, self.num_beams,
            self.steps_per_ray, self.noise_std,
            return_free=return_free
        )
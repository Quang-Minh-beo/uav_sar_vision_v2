"""
Full-body robot collision checking & LiDAR collision wrapper.
Uses teacher's Differential_Robot.get_robot_corners() and lidar.check_collision_lidar().
"""
from typing import Iterable, Optional, Tuple
import numpy as np
import matplotlib.patches as patches

from src.teacher_base.lidar import check_collision_lidar


def _sat_polygons_intersect(poly_a: np.ndarray, poly_b: np.ndarray) -> bool:
    """Separating Axis Theorem (SAT) for two convex 2D polygons (N x 2)."""
    for poly in (poly_a, poly_b):
        n = len(poly)
        for i in range(n):
            edge = poly[(i + 1) % n] - poly[i]
            axis = np.array([-edge[1], edge[0]], dtype=float)
            norm = np.linalg.norm(axis)
            if norm < 1e-12:
                continue
            axis /= norm
            proj_a = poly_a @ axis
            proj_b = poly_b @ axis
            if proj_a.max() < proj_b.min() or proj_b.max() < proj_a.min():
                return False
    return True


def _point_to_segment_dist_sq(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.sum((p - a) ** 2))
    t = max(0.0, min(1.0, float(np.dot(p - a, ab) / denom)))
    proj = a + t * ab
    diff = p - proj
    return float(np.dot(diff, diff))


def _point_in_convex_polygon(pt: np.ndarray, poly: np.ndarray) -> bool:
    signs = []
    n = len(poly)
    for i in range(n):
        e = poly[(i + 1) % n] - poly[i]
        v = pt - poly[i]
        cross = e[0] * v[1] - e[1] * v[0]
        if abs(cross) > 1e-12:
            signs.append(cross > 0)
    return len(set(signs)) <= 1


def _poly_circle_intersect(poly: np.ndarray, center: np.ndarray, radius: float) -> bool:
    if _point_in_convex_polygon(center, poly):
        return True
    r_sq = radius * radius
    n = len(poly)
    for i in range(n):
        if _point_to_segment_dist_sq(center, poly[i], poly[(i + 1) % n]) <= r_sq:
            return True
    return False


def check_full_body_collision(
    robot,
    obstacles: Iterable,
    pose: Optional[Tuple[float, float, float]] = None,
    world_bounds: Optional[Tuple[float, float, float, float]] = None,
) -> bool:
    """
    Check full oriented bounding box of Differential_Robot against
    matplotlib.patches.Rectangle, matplotlib.patches.Circle, and optional world_bounds.
    """
    x, y, theta = pose if pose is not None else (robot.x, robot.y, robot.theta)
    corners = robot.get_robot_corners(x, y, theta)

    if world_bounds is not None:
        x_min, x_max, y_min, y_max = world_bounds
        if (
            corners[:, 0].min() < x_min
            or corners[:, 0].max() > x_max
            or corners[:, 1].min() < y_min
            or corners[:, 1].max() > y_max
        ):
            return True

    obs_list = obstacles.obs if hasattr(obstacles, "obs") else list(obstacles)
    for ob in obs_list:
        if isinstance(ob, patches.Rectangle):
            b = ob.get_bbox()
            rect_poly = np.array([
                [b.xmin, b.ymin],
                [b.xmax, b.ymin],
                [b.xmax, b.ymax],
                [b.xmin, b.ymax],
            ], dtype=float)
            if _sat_polygons_intersect(corners, rect_poly):
                return True
        elif isinstance(ob, patches.Circle):
            center = np.array(ob.center, dtype=float)
            if _poly_circle_intersect(corners, center, float(ob.radius)):
                return True
    return False


def check_lidar_safety_collision(
    x: float,
    y: float,
    theta: float,
    obstacles: Iterable,
    safety_front: float = 0.8,
    safety_side: float = 0.3,
    num_beams: int = 36,
) -> bool:
    """Delegates to teacher's check_collision_lidar."""
    return check_collision_lidar(
        x, y, theta, obstacles,
        safety_front=safety_front,
        safety_side=safety_side,
        num_beams=num_beams,
    )

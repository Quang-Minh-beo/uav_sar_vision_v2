"""
A* Global Path Planner.
Algorithm based on teacher's BTH2_AllAlgorithms_pdf/AStar PLanner.pdf,
upgraded to plan over EnhancedOccupancyGridMap with safety inflation,
corner-cutting prevention, unknown-cell safety, and dynamic path validation.
"""
import heapq
import math
from typing import List, Optional, Tuple
import numpy as np

from src.mapping.occupancy_grid import EnhancedOccupancyGridMap


class AStarPlanner:
    """8-connected A* global planner on OccupancyGridMap."""

    def __init__(
        self,
        robot_radius: float = 1.12,  # hypot(2.0/2, 1.0/2)
        inflation_margin: float = 0.35,
        allow_unknown: bool = False,
    ):
        self.robot_radius = float(robot_radius)
        self.inflation_margin = float(inflation_margin)
        self.allow_unknown = bool(allow_unknown)

    def _find_nearest_free(
        self, occ_mask: np.ndarray, start_rc: Tuple[int, int], max_radius: int = 6
    ) -> Optional[Tuple[int, int]]:
        r0, c0 = start_rc
        h, w = occ_mask.shape
        if 0 <= r0 < h and 0 <= c0 < w and not occ_mask[r0, c0]:
            return (r0, c0)
        best = None
        best_d2 = float("inf")
        for dr in range(-max_radius, max_radius + 1):
            for dc in range(-max_radius, max_radius + 1):
                nr, nc = r0 + dr, c0 + dc
                if 0 <= nr < h and 0 <= nc < w and not occ_mask[nr, nc]:
                    d2 = dr * dr + dc * dc
                    if d2 < best_d2:
                        best_d2 = d2
                        best = (nr, nc)
        return best

    def plan(
        self,
        grid_map: EnhancedOccupancyGridMap,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        allow_unknown: Optional[bool] = None,
        simplify: bool = True,
    ) -> Optional[np.ndarray]:
        """
        Plan collision-free path from start_xy to goal_xy on grid_map.
        Returns (N, 2) numpy array of world waypoints, or None if no path exists.
        """
        use_unknown = self.allow_unknown if allow_unknown is None else bool(allow_unknown)
        inflation_r = self.robot_radius + self.inflation_margin
        occ_mask = grid_map.get_inflated_obstacle_mask(
            inflation_radius=inflation_r,
            treat_unknown_as_occupied=not use_unknown,
        )

        sr, sc = grid_map.world_to_grid(start_xy[0], start_xy[1])
        gr, gc = grid_map.world_to_grid(goal_xy[0], goal_xy[1])

        if not grid_map.is_inside(sr, sc) or not grid_map.is_inside(gr, gc):
            return None

        # Allow robot's own immediate footprint cell to escape slight inflation overlap
        start_rc = self._find_nearest_free(occ_mask, (sr, sc), max_radius=4)
        if start_rc is None:
            return None
        if occ_mask[gr, gc]:
            # Goal itself is inside obstacle/unknown -> cannot reach safely
            return None
        goal_rc = (gr, gc)

        path_rc = self._astar_search(occ_mask, start_rc, goal_rc)
        if path_rc is None:
            return None

        pts = [grid_map.grid_to_world(r, c) for (r, c) in path_rc]
        pts[0] = (float(start_xy[0]), float(start_xy[1]))
        pts[-1] = (float(goal_xy[0]), float(goal_xy[1]))
        arr = np.asarray(pts, dtype=float)
        if simplify and len(arr) > 2:
            arr = self._thin_path(arr, min_spacing=max(0.4, grid_map.res * 2.0))
        return arr

    def _astar_search(
        self,
        occ: np.ndarray,
        start: Tuple[int, int],
        goal: Tuple[int, int],
    ) -> Optional[List[Tuple[int, int]]]:
        h, w = occ.shape
        open_heap = []
        heapq.heappush(open_heap, (0.0, start))
        came_from = {start: None}
        g_score = {start: 0.0}
        closed = set()

        neighbors = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1),
        ]

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal:
                path = []
                node = current
                while node is not None:
                    path.append(node)
                    node = came_from[node]
                path.reverse()
                return path
            closed.add(current)

            cr, cc = current
            for dr, dc in neighbors:
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < h and 0 <= nc < w):
                    continue
                if occ[nr, nc]:
                    continue
                # Prevent diagonal corner-cutting through occupied cells
                if dr != 0 and dc != 0:
                    if occ[cr + dr, cc] or occ[cr, cc + dc]:
                        continue

                step = math.hypot(dr, dc)
                tentative_g = g_score[current] + step
                nbr = (nr, nc)
                if nbr not in g_score or tentative_g < g_score[nbr]:
                    g_score[nbr] = tentative_g
                    heuristic = math.hypot(goal[0] - nr, goal[1] - nc)
                    came_from[nbr] = current
                    heapq.heappush(open_heap, (tentative_g + heuristic, nbr))
        return None

    @staticmethod
    def _thin_path(path: np.ndarray, min_spacing: float = 0.5) -> np.ndarray:
        kept = [path[0]]
        for pt in path[1:-1]:
            if np.hypot(pt[0] - kept[-1][0], pt[1] - kept[-1][1]) >= min_spacing:
                kept.append(pt)
        kept.append(path[-1])
        return np.asarray(kept, dtype=float)

    def is_path_valid(
        self,
        path: Optional[np.ndarray],
        grid_map: EnhancedOccupancyGridMap,
        allow_unknown: Optional[bool] = None,
    ) -> bool:
        if path is None or len(path) == 0:
            return False
        use_unknown = self.allow_unknown if allow_unknown is None else bool(allow_unknown)
        occ_mask = grid_map.get_inflated_obstacle_mask(
            inflation_radius=self.robot_radius + self.inflation_margin * 0.7,
            treat_unknown_as_occupied=not use_unknown,
        )
        for pt in path:
            r, c = grid_map.world_to_grid(pt[0], pt[1])
            if not grid_map.is_inside(r, c) or occ_mask[r, c]:
                return False
        return True

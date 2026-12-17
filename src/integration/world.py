"""
World Environment managing static walls, static obstacles, and dynamic obstacles.
Inherits teacher's Obstacle and DynamicObstacle from src/teacher_base/Obstacle.py.
"""
from typing import List, Tuple
import matplotlib.patches as patches

from src.teacher_base.Obstacle import Obstacle, DynamicObstacle


class WorldEnvironment:
    """2D simulation world with preset scenarios for testing and GUI."""

    def __init__(self, bounds: Tuple[float, float, float, float] = (-20.0, 20.0, -20.0, 20.0)):
        self.bounds = bounds
        self.static_obstacles = Obstacle()
        self.dynamic_obstacles: List[DynamicObstacle] = []
        self.walls: List[patches.Patch] = []
        self._build_walls()

    def _build_walls(self) -> None:
        x_min, x_max, y_min, y_max = self.bounds
        w = x_max - x_min
        h = y_max - y_min
        t = 1.0
        self.walls = [
            patches.Rectangle((x_min, y_min), t, h, color="black"),
            patches.Rectangle((x_max - t, y_min), t, h, color="black"),
            patches.Rectangle((x_min, y_min), w, t, color="black"),
            patches.Rectangle((x_min, y_max - t), w, t, color="black"),
        ]

    def clear(self) -> None:
        self.static_obstacles.clear()
        self.dynamic_obstacles.clear()

    def get_all_obstacles(self) -> List[patches.Patch]:
        dyn_patches = [d.patch for d in self.dynamic_obstacles]
        return list(self.static_obstacles.obs) + dyn_patches + self.walls

    def get_non_wall_obstacles(self) -> List[patches.Patch]:
        dyn_patches = [d.patch for d in self.dynamic_obstacles]
        return list(self.static_obstacles.obs) + dyn_patches

    def step_dynamic_obstacles(self, dt: float) -> None:
        x_min, x_max, y_min, y_max = self.bounds
        margin = 1.5
        for dob in self.dynamic_obstacles:
            dob.update(dt)
            p = dob.patch
            if isinstance(p, patches.Rectangle):
                x, y = p.get_xy()
                w, h = p.get_width(), p.get_height()
                if x <= x_min + margin or x + w >= x_max - margin:
                    dob.velocity[0] *= -1.0
                if y <= y_min + margin or y + h >= y_max - margin:
                    dob.velocity[1] *= -1.0
            elif isinstance(p, patches.Circle):
                cx, cy = p.center
                r = p.radius
                if cx - r <= x_min + margin or cx + r >= x_max - margin:
                    dob.velocity[0] *= -1.0
                if cy - r <= y_min + margin or cy + r >= y_max - margin:
                    dob.velocity[1] *= -1.0

    def load_scenario(self, name: str) -> None:
        """Load one of the standard simulation/test scenarios."""
        self.clear()
        if name == "empty":
            return
        elif name == "teacher_default":
            # Matches teacher's main.py in Code_Mapping_GridMap V4
            self.static_obstacles.add(patches.Rectangle((-6, -5), 3.2, 3.2, color="gray"))
            self.static_obstacles.add(patches.Circle((10, 11), 2.0, color="gray"))
            self.static_obstacles.add(patches.Rectangle((5, -10), 6.0, 2.3, color="dimgray"))
        elif name == "single_static":
            self.static_obstacles.add(patches.Rectangle((4.0, -1.5), 2.5, 3.0, color="gray"))
        elif name == "multi_obstacles":
            self.static_obstacles.add(patches.Rectangle((3.5, -2.0), 2.5, 4.0, color="gray"))
            self.static_obstacles.add(patches.Circle((8.5, 3.5), 1.8, color="gray"))
            self.static_obstacles.add(patches.Rectangle((7.0, -7.0), 4.0, 2.5, color="dimgray"))
            self.static_obstacles.add(patches.Circle((-6.0, 5.0), 2.0, color="gray"))
            self.static_obstacles.add(patches.Rectangle((-8.0, -8.0), 3.5, 3.5, color="dimgray"))
        elif name == "narrow_passage":
            # Corridor of width ~3.2m (robot width=1.0m, length=2.0m)
            self.static_obstacles.add(patches.Rectangle((3.0, 1.8), 6.0, 10.0, color="gray"))
            self.static_obstacles.add(patches.Rectangle((3.0, -11.8), 6.0, 10.0, color="gray"))
        elif name == "dynamic_obstacle":
            self.static_obstacles.add(patches.Rectangle((8.0, 3.0), 2.5, 2.5, color="gray"))
            dyn = patches.Circle((5.0, -4.0), 1.2, color="orange")
            self.dynamic_obstacles.append(DynamicObstacle(dyn, velocity=(0.0, 0.8)))
        elif name == "no_path":
            # Sealed box around origin
            self.static_obstacles.add(patches.Rectangle((-4.0, 3.0), 8.0, 1.5, color="gray"))
            self.static_obstacles.add(patches.Rectangle((-4.0, -4.5), 8.0, 1.5, color="gray"))
            self.static_obstacles.add(patches.Rectangle((-4.5, -4.5), 1.5, 9.0, color="gray"))
            self.static_obstacles.add(patches.Rectangle((3.0, -4.5), 1.5, 9.0, color="gray"))
        else:
            raise ValueError(f"Unknown scenario: {name}")

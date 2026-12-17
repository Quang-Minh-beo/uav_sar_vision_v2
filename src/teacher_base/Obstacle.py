# Obstacle.py

import numpy as np
from matplotlib.patches import FancyArrowPatch
import matplotlib.transforms as transforms
import matplotlib.patches as patches


def create_obstacles():
        obs_manager = Obstacle()
        # Add the same obstacles you used originally
        obs_manager.add(patches.Rectangle((-5, -5), 3, 3, color='gray'))
        obs_manager.add(patches.Circle((10, 10), 2, color='gray'))
        obs_manager.add(patches.Rectangle((5, -10), 6, 2, color='dimgray'))
        return obs_manager.obs  # Return the list of patches

class Obstacle:
    def __init__(self):
       self.obs = []
    
    def add(self,new_obs):
        self.obs.append(new_obs)

    def clear(self):
        self.obs.clear()

    def remove(self, obs_to_remove):
        if obs_to_remove in self.obs:
            self.obs.remove(obs_to_remove)

    def generate_random_obstacles(self, count=5, area=(-10, 10)):
        for _ in range(count):
            x, y = np.random.uniform(*area, size=2)
            w, h = np.random.uniform(1.0, 3.0, size=2)
            self.add(patches.Rectangle((x, y), w, h, color='gray'))

    def label_obstacles(self, ax):
        for i, obs in enumerate(self.obs):
            if isinstance(obs, patches.Rectangle):
                x, y = obs.get_xy()
                ax.text(x, y, f"Obs {i}", fontsize=8, color="red")
            elif isinstance(obs, patches.Circle):
                x, y = obs.center
                ax.text(x, y, f"Obs {i}", fontsize=8, color="red")

class DynamicObstacle:
    def __init__(self, patch, velocity):
        """
        patch: a matplotlib patch (Rectangle or Circle)
        velocity: tuple (vx, vy) in units per second
        """
        self.patch = patch
        self.velocity = np.array(velocity, dtype=float)
    
    def update(self, dt):
        # Move the patch by velocity * dt
        if isinstance(self.patch, patches.Rectangle):
            x, y = self.patch.get_xy()
            new_x = x + self.velocity[0] * dt
            new_y = y + self.velocity[1] * dt
            self.patch.set_xy((new_x, new_y))
        
        elif isinstance(self.patch, patches.Circle):
            x, y = self.patch.center
            new_x = x + self.velocity[0] * dt
            new_y = y + self.velocity[1] * dt
            self.patch.center = (new_x, new_y)
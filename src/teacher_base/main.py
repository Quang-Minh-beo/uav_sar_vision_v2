# main.py

import tkinter as tk
import matplotlib.patches as patches

import Robot as rob
import Obstacle as obs_set
from GUI import RobotSimulatorGUI
from lidar import simulate_lidar 

def main():
    dt = 0.1
    L  = 1.0

    # Robot
    robot = rob.Differential_Robot(
        L, robot_length=2.0, robot_width=1.0,
        wheel_length=0.5, wheel_width=0.5
    )

    # Stactic Obstacles 
    static_obs = obs_set.Obstacle()
    static_obs.add(patches.Rectangle((-6, -5), 3.2, 3.2, color='gray'))
    static_obs.add(patches.Circle((10, 11), 2, color='gray'))
    static_obs.add(patches.Rectangle((5, -10), 6, 2.3, color='dimgray'))

    # Add walls
    walls = [
        patches.Rectangle((-20, -20), 1, 35, color='black'),   
        patches.Rectangle((19, -20), 1, 40, color='black'),
        patches.Rectangle((-20, -20), 40, 1, color='black'),
        patches.Rectangle((-20, 19), 40, 1, color='black')
    ]

    # Main window
    root = tk.Tk()
    root.title("Autonomous Robot Mapping (Optimized)")

    # Create obstacles
    lidar_obs = list(static_obs.obs) + walls

    app = RobotSimulatorGUI(
        root, robot, static_obs, dt=dt,
        lidar_func=simulate_lidar,
        lidar_obstacles=lidar_obs
    )

    root.mainloop()

if __name__ == "__main__":
    main()

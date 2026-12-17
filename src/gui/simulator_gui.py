"""
Unified Tkinter + Matplotlib GUI for Autonomous Mobile Robot (MVP 1 + MVP 2 + MVP 3).
Follows teacher's RobotSimulatorGUI pattern (FigureCanvasTkAgg + FuncAnimation),
while delegating all simulation, SLAM, A*, and DWA computation to AutonomousRobotSimulator.
"""
import copy
import os
import tkinter as tk
from tkinter import filedialog
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation

from src.integration.simulator import AutonomousRobotSimulator, StepTelemetry


class UnifiedRobotGUI:
    """Unified GUI displaying World, LiDAR Ego, Point Cloud, and Occupancy Grid."""

    def __init__(self, root: tk.Tk, sim: AutonomousRobotSimulator):
        self.root = root
        self.sim = sim
        self.running = True
        self.awaiting_goal_click = False
        self.manual_speed = 1.0
        self.manual_turn = 1.0

        self.root.title("Autonomous Mobile Robot - Integrated Simulation (MVP 1 + 2 + 3)")

        # ==== 2x2 Figure Setup ====
        self.fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), constrained_layout=True)
        self.ax_world = axes[0, 0]
        self.ax_ego = axes[0, 1]
        self.ax_pc = axes[1, 0]
        self.ax_grid = axes[1, 1]

        x_min, x_max, y_min, y_max = self.sim.bounds
        for ax in (self.ax_world, self.ax_ego, self.ax_pc, self.ax_grid):
            ax.set_aspect("equal")
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.grid(True, alpha=0.3)

        # 1. World View
        self.ax_world.set_title("1. World View (GT / Odom / ICP / EKF+ICP / A* / DWA)", fontsize=9)
        self._world_patches = []
        self._draw_world_obstacles()

        for part in [
            self.sim.robot.robot_body,
            self.sim.robot.left_wheel,
            self.sim.robot.right_wheel,
            self.sim.robot.head_marker,
        ]:
            part.set_zorder(6)
            self.ax_world.add_patch(part)
        for arrow in [
            self.sim.robot.heading_arrow,
            self.sim.robot.left_arrow,
            self.sim.robot.right_arrow,
        ]:
            arrow.set_zorder(7)
            self.ax_world.add_artist(arrow)

        (self.line_gt,) = self.ax_world.plot([], [], "b-", lw=1.4, label="Ground Truth", zorder=3)
        (self.line_odom,) = self.ax_world.plot([], [], "g--", lw=1.0, label="Odometry", zorder=3)
        (self.line_icp,) = self.ax_world.plot([], [], "m:", lw=1.1, label="ICP Only", zorder=3)
        (self.line_ekf,) = self.ax_world.plot([], [], "c-", lw=1.5, label="EKF+ICP", zorder=4)
        (self.line_astar_w,) = self.ax_world.plot([], [], "y-", lw=1.8, label="A* Path", zorder=4)
        (self.line_dwa_w,) = self.ax_world.plot([], [], "r-", lw=1.5, label="DWA Traj", zorder=5)
        self.sc_lidar_world = self.ax_world.scatter([], [], s=4, c="orange", alpha=0.6, label="LiDAR Hits", zorder=2)
        (self.goal_marker_w,) = self.ax_world.plot([], [], "r*", ms=10, zorder=8)
        self.ax_world.legend(loc="upper right", fontsize=6.5, ncol=2)

        # 2. LiDAR Scan View (Robot Frame)
        self.ax_ego.set_title("2. LiDAR Scan (Robot Frame)", fontsize=9)
        self.ax_ego.set_xlim(-self.sim.lidar.lidar.max_range - 1, self.sim.lidar.lidar.max_range + 1)
        self.ax_ego.set_ylim(-self.sim.lidar.lidar.max_range - 1, self.sim.lidar.lidar.max_range + 1)
        self.ego_robot = patches.Rectangle((-0.5, -0.3), 1.0, 0.6, fc="white", ec="black", zorder=4)
        self.ax_ego.add_patch(self.ego_robot)
        self.ax_ego.arrow(0, 0, 1.0, 0, width=0.08, color="red", zorder=5)
        self.sc_ego = self.ax_ego.scatter([], [], s=8, c="tab:blue", zorder=3)

        # 3. Point Cloud Map
        self.ax_pc.set_title("3. Point Cloud Map", fontsize=9)
        self.sc_pc = self.ax_pc.scatter([], [], s=3, c="darkred", zorder=2)
        (self.line_pc_ekf,) = self.ax_pc.plot([], [], "c-", lw=1.2, label="Est Pose Path", zorder=3)
        self.ax_pc.legend(loc="upper right", fontsize=7)

        # 4. Occupancy Grid Map
        self.ax_grid.set_title("4. Occupancy Grid Map (Click to Set Goal)", fontsize=9)
        self.map_img = self.ax_grid.imshow(
            self.sim.grid_map.get_probability_map(),
            cmap="gray_r",
            origin="lower",
            extent=[x_min, x_max, y_min, y_max],
            vmin=0.0,
            vmax=1.0,
            zorder=1,
        )
        (self.line_astar_g,) = self.ax_grid.plot([], [], "y-", lw=1.6, label="A* Global", zorder=3)
        (self.line_ekf_g,) = self.ax_grid.plot([], [], "c-", lw=1.2, label="Est Path", zorder=4)
        (self.est_dot_g,) = self.ax_grid.plot([], [], "co", ms=6, zorder=5)
        (self.goal_marker_g,) = self.ax_grid.plot([], [], "r*", ms=10, zorder=6)
        self.ax_grid.legend(loc="upper right", fontsize=7)

        # Embed Figure in Tk
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # Status Panel
        self._create_status_panel()

        # Controls Panel
        self._create_controls()

        # Bindings
        self.root.bind("<KeyPress>", self._on_key)
        self.canvas.mpl_connect("button_press_event", self._on_click)

        self.ani = FuncAnimation(
            self.fig,
            self._update_frame,
            interval=int(self.sim.dt * 1000),
            blit=False,
            cache_frame_data=False,
        )

    def _draw_world_obstacles(self) -> None:
        for p in self._world_patches:
            p.remove()
        self._world_patches.clear()
        for ob in self.sim.world.get_all_obstacles():
            p_copy = copy.copy(ob)
            p_copy.set_zorder(2)
            self.ax_world.add_patch(p_copy)
            self._world_patches.append(p_copy)

    def _create_status_panel(self) -> None:
        sf = tk.LabelFrame(self.root, text="Robot & System Status", padx=6, pady=4)
        sf.pack(fill="x", padx=6, pady=2)

        self.lbl_pose = tk.Label(sf, text="Pose: X=0.00, Y=0.00, Theta=0.0°", width=34, anchor="w")
        self.lbl_vel = tk.Label(sf, text="Vel: v=0.00 m/s, w=0.00 rad/s", width=30, anchor="w")
        self.lbl_wheels = tk.Label(sf, text="Wheels: v_l=0.00, v_r=0.00", width=28, anchor="w")
        self.lbl_lidar = tk.Label(sf, text="LiDAR: ready", width=28, anchor="w")

        self.lbl_coll = tk.Label(sf, text="Collision: NO (0)", width=20, anchor="w")
        self.lbl_map = tk.Label(sf, text="Mapping: PC=0", width=28, anchor="w")
        self.lbl_loc = tk.Label(sf, text="Localization: SLAM", width=30, anchor="w")
        self.lbl_nav = tk.Label(sf, text="Nav: IDLE | Goal: None", width=36, anchor="w")

        self.lbl_pose.grid(row=0, column=0, sticky="w", padx=4)
        self.lbl_vel.grid(row=0, column=1, sticky="w", padx=4)
        self.lbl_wheels.grid(row=0, column=2, sticky="w", padx=4)
        self.lbl_lidar.grid(row=0, column=3, sticky="w", padx=4)

        self.lbl_coll.grid(row=1, column=0, sticky="w", padx=4)
        self.lbl_map.grid(row=1, column=1, sticky="w", padx=4)
        self.lbl_loc.grid(row=1, column=2, sticky="w", padx=4)
        self.lbl_nav.grid(row=1, column=3, sticky="w", padx=4)

    def _create_controls(self) -> None:
        cf = tk.Frame(self.root)
        cf.pack(fill="x", padx=6, pady=4)

        # Simulation controls
        sim_f = tk.LabelFrame(cf, text="Simulation")
        sim_f.pack(side="left", padx=4)
        tk.Button(sim_f, text="Start", width=7, command=self._on_start).grid(row=0, column=0, padx=2, pady=2)
        tk.Button(sim_f, text="Pause", width=7, command=self._on_pause).grid(row=0, column=1, padx=2, pady=2)
        tk.Button(sim_f, text="Stop", width=7, command=self._on_stop).grid(row=1, column=0, padx=2, pady=2)
        tk.Button(sim_f, text="Reset", width=7, command=self._on_reset).grid(row=1, column=1, padx=2, pady=2)

        # Manual drive controls
        drv_f = tk.LabelFrame(cf, text="Manual Drive (WASD)")
        drv_f.pack(side="left", padx=4)
        tk.Button(drv_f, text="Fwd (W)", width=8, command=lambda: self._manual_cmd(1.0, 1.0)).grid(row=0, column=1)
        tk.Button(drv_f, text="Left (A)", width=8, command=lambda: self._manual_cmd(-0.6, 0.6)).grid(row=1, column=0)
        tk.Button(drv_f, text="Brake", width=8, command=lambda: self._manual_cmd(0.0, 0.0)).grid(row=1, column=1)
        tk.Button(drv_f, text="Right (D)", width=8, command=lambda: self._manual_cmd(0.6, -0.6)).grid(row=1, column=2)
        tk.Button(drv_f, text="Back (S)", width=8, command=lambda: self._manual_cmd(-0.8, -0.8)).grid(row=2, column=1)

        # Modes & Goal
        mode_f = tk.LabelFrame(cf, text="Modes & Navigation")
        mode_f.pack(side="left", padx=4)
        tk.Button(mode_f, text="Manual Mode", width=15, command=self._on_manual_mode).grid(row=0, column=0, padx=2, pady=2)
        tk.Button(mode_f, text="Autonomous Mode", width=15, command=self._on_auto_mode).grid(row=0, column=1, padx=2, pady=2)
        tk.Button(mode_f, text="Mapping Mode (GT)", width=15, command=lambda: self.sim.set_slam_mode("mapping_gt")).grid(row=1, column=0, padx=2, pady=2)
        tk.Button(mode_f, text="SLAM Mode (EKF+ICP)", width=15, command=lambda: self.sim.set_slam_mode("slam")).grid(row=1, column=1, padx=2, pady=2)
        tk.Button(mode_f, text="Set Goal (Click)", width=15, command=self._on_set_goal_btn).grid(row=2, column=0, padx=2, pady=2)
        tk.Button(mode_f, text="Clear Goal", width=15, command=self._on_clear_goal).grid(row=2, column=1, padx=2, pady=2)

        # Local Planner selection (DWA / ANN / Hybrid)
        plan_f = tk.LabelFrame(cf, text="Local Planner")
        plan_f.pack(side="left", padx=4)
        tk.Button(plan_f, text="Planner: DWA", width=14, command=lambda: self.sim.set_local_planner("dwa")).grid(row=0, column=0, padx=2, pady=2)
        tk.Button(plan_f, text="Planner: ANN", width=14, command=lambda: self.sim.set_local_planner("ann")).grid(row=1, column=0, padx=2, pady=2)
        tk.Button(plan_f, text="Planner: Hybrid", width=14, command=lambda: self.sim.set_local_planner("hybrid")).grid(row=2, column=0, padx=2, pady=2)

        # Map I/O
        map_f = tk.LabelFrame(cf, text="Map Management")
        map_f.pack(side="left", padx=4)
        tk.Button(map_f, text="Save Map", width=12, command=self._on_save_map).grid(row=0, column=0, padx=2, pady=2)
        tk.Button(map_f, text="Load Map", width=12, command=self._on_load_map).grid(row=0, column=1, padx=2, pady=2)
        tk.Button(map_f, text="Reset Map", width=12, command=self._on_reset_map).grid(row=1, column=0, padx=2, pady=2)
        tk.Button(map_f, text="Wall Soft/Lock", width=12, command=self._on_toggle_wall).grid(row=1, column=1, padx=2, pady=2)

    def _manual_cmd(self, vl: float, vr: float) -> None:
        self.running = True
        self.sim.set_manual_command(vl, vr)

    def _on_start(self) -> None:
        self.running = True

    def _on_pause(self) -> None:
        self.running = False

    def _on_stop(self) -> None:
        self.running = False
        self.sim.set_manual_command(0.0, 0.0)

    def _on_reset(self) -> None:
        self.sim.reset(reset_maps=True)
        self._draw_world_obstacles()

    def _on_manual_mode(self) -> None:
        self.sim.auto_mode = False
        self.sim.nav_status = "MANUAL"

    def _on_auto_mode(self) -> None:
        if self.sim.goal is not None:
            self.sim.auto_mode = True
            self.sim.goal_reached = False
            self.running = True

    def _on_set_goal_btn(self) -> None:
        self.awaiting_goal_click = True
        self.lbl_nav.config(text="Nav: Click on World or Grid to set Goal")

    def _on_clear_goal(self) -> None:
        self.sim.clear_goal()

    def _on_save_map(self) -> None:
        os.makedirs("maps", exist_ok=True)
        filepath = filedialog.asksaveasfilename(
            initialdir="maps",
            defaultextension=".npz",
            filetypes=[("NumPy Map", "*.npz")],
        )
        if filepath:
            self.sim.grid_map.save_to_npz(filepath)

    def _on_load_map(self) -> None:
        filepath = filedialog.askopenfilename(
            initialdir="maps",
            filetypes=[("NumPy Map", "*.npz")],
        )
        if filepath:
            self.sim.grid_map.load_from_npz(filepath)
            self.sim.set_slam_mode("localization")

    def _on_reset_map(self) -> None:
        self.sim.grid_map.reset()
        self.sim.point_cloud.reset()

    def _on_toggle_wall(self) -> None:
        next_mode = "lock" if self.sim.grid_map.wall_mode == "soft" else "soft"
        self.sim.grid_map.set_wall_mode(next_mode)

    def _on_key(self, event) -> None:
        ch = event.char.lower()
        if ch == "w":
            self._manual_cmd(1.0, 1.0)
        elif ch == "s":
            self._manual_cmd(-0.8, -0.8)
        elif ch == "a":
            self._manual_cmd(-0.6, 0.6)
        elif ch == "d":
            self._manual_cmd(0.6, -0.6)
        elif ch == " ":
            self._manual_cmd(0.0, 0.0)
        elif ch == "r":
            self._on_reset()

    def _on_click(self, event) -> None:
        if event.inaxes not in (self.ax_world, self.ax_grid):
            return
        if event.xdata is None or event.ydata is None:
            return
        self.awaiting_goal_click = False
        self.running = True
        self.sim.set_goal((event.xdata, event.ydata))

    def _update_frame(self, _) -> None:
        if not self.running:
            return
        tel: StepTelemetry = self.sim.step()
        self._render_telemetry(tel)

    def _render_telemetry(self, tel: StepTelemetry) -> None:
        # Update dynamic obstacles in World View if any exist
        if self.sim.world.dynamic_obstacles:
            self._draw_world_obstacles()

        self.sim.robot.update_graphics(self.ax_world, pose=tel.gt_pose)

        gt = np.asarray(self.sim.slam.gt_path)
        odom = np.asarray(self.sim.slam.odom_path)
        icp = np.asarray(self.sim.slam.icp_path)
        ekf = np.asarray(self.sim.slam.ekf_icp_path)

        self.line_gt.set_data(gt[:, 0], gt[:, 1])
        self.line_odom.set_data(odom[:, 0], odom[:, 1])
        self.line_icp.set_data(icp[:, 0], icp[:, 1])
        self.line_ekf.set_data(ekf[:, 0], ekf[:, 1])

        if tel.global_path is not None and len(tel.global_path) > 0:
            self.line_astar_w.set_data(tel.global_path[:, 0], tel.global_path[:, 1])
            self.line_astar_g.set_data(tel.global_path[:, 0], tel.global_path[:, 1])
        else:
            self.line_astar_w.set_data([], [])
            self.line_astar_g.set_data([], [])

        if tel.dwa_traj is not None and len(tel.dwa_traj) > 0:
            dwa_arr = np.asarray(tel.dwa_traj, dtype=float)
            self.line_dwa_w.set_data(dwa_arr[:, 0], dwa_arr[:, 1])
        else:
            self.line_dwa_w.set_data([], [])

        self.sc_lidar_world.set_offsets(
            tel.hits_world if len(tel.hits_world) > 0 else np.empty((0, 2))
        )
        self.sc_ego.set_offsets(
            tel.hits_ego if len(tel.hits_ego) > 0 else np.empty((0, 2))
        )

        pc_pts = self.sim.point_cloud.get_points()
        self.sc_pc.set_offsets(pc_pts if len(pc_pts) > 0 else np.empty((0, 2)))
        self.line_pc_ekf.set_data(ekf[:, 0], ekf[:, 1])

        self.map_img.set_data(self.sim.grid_map.get_probability_map())
        self.line_ekf_g.set_data(ekf[:, 0], ekf[:, 1])
        self.est_dot_g.set_data([tel.active_pose[0]], [tel.active_pose[1]])

        if tel.goal is not None:
            self.goal_marker_w.set_data([tel.goal[0]], [tel.goal[1]])
            self.goal_marker_g.set_data([tel.goal[0]], [tel.goal[1]])
        else:
            self.goal_marker_w.set_data([], [])
            self.goal_marker_g.set_data([], [])

        # Update status labels
        x, y, th = tel.active_pose
        self.lbl_pose.config(text=f"Pose ({tel.slam_mode}): X={x:.2f}, Y={y:.2f}, Th={np.rad2deg(th):.1f}°")
        self.lbl_vel.config(text=f"Vel: v={tel.v:.2f} m/s, w={tel.omega:.2f} rad/s")
        self.lbl_wheels.config(text=f"Wheels: v_l={tel.v_l:.2f}, v_r={tel.v_r:.2f}")
        self.lbl_lidar.config(text=f"LiDAR: {tel.lidar_status}")
        self.lbl_coll.config(text=f"Collision: {'YES' if tel.collision else 'NO'} ({tel.collision_count})")
        self.lbl_map.config(text=f"Mapping: {tel.mapping_status}")
        self.lbl_loc.config(text=f"Loc: {tel.localization_status}")
        goal_str = f"({tel.goal[0]:.1f}, {tel.goal[1]:.1f})" if tel.goal else "None"
        self.lbl_nav.config(text=f"Nav[{self.sim.local_planner_mode.upper()}]: {tel.nav_status} | Goal: {goal_str}")

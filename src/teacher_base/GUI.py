# GUI.py
import os
import tkinter as tk
from tkinter import filedialog
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation

from DWA_planner import DWA_Planner
from OccupancyGrid import OccupancyGridMap
from ICP import ICP_Localizer


ROTATE_EGO_VIEW_CCW_90 = True  # ego map xoay +90°
ARROW_DIR = (0, 0.9)


class RobotSimulatorGUI:
    def __init__(self, root, robot, obstacles, dt=0.1,
                 lidar_func=None, lidar_obstacles=None):
        self.root = root
        self.robot = robot
        self.obstacles = obstacles
        self.dt = float(dt)
        self.lidar_func = lidar_func
        self.lidar_obstacles = lidar_obstacles

        # LiDAR config
        self.lidar_max_range = 12.0
        self.lidar_num_beams = 180
        self.lidar_noise = 0.03
        self.lidar_offset_rad = np.deg2rad(90.0)

        # Lịch sử quỹ đạo ước lượng
        self.x_hist, self.y_hist = [], []
        self.frame_count = 0

        # Chế độ bản đồ: True = 1. Vẽ map mới (SLAM) | False = 2. Load map (Localization)
        self.mapping_enabled = True

        # --- Occupancy Grid Map ---
        self.grid_map = OccupancyGridMap(
            x_min=-20.0, x_max=20.0, y_min=-20.0, y_max=20.0, resolution=0.2
        )

        # --- Bộ định vị ICP + EKF ---
        self.localizer = ICP_Localizer(initial_pose=(0.0, 0.0, 0.0))

        # --- DWA Planner ---
        self.safety_margin = 0.4
        self.dwa = DWA_Planner(
            self.robot, dt=self.dt, predict_time=2.0,
            grid_map=self.grid_map, safety_margin=self.safety_margin
        )
        self.dwa.max_speed = 1.0
        self.goal_tolerance = 0.35
        self.auto_mode = False
        self.destination_reached = False
        self.goal = None
        self.goal_marker = None

        # ==== Figure setup ====
        self.fig, (self.ax_ego, self.ax_map) = plt.subplots(
            1, 2, figsize=(10, 4.8), constrained_layout=True
        )
        for ax in (self.ax_ego, self.ax_map):
            ax.set_aspect('equal')
            ax.set_xlim(-20, 20)
            ax.set_ylim(-20, 20)
            ax.grid(True, alpha=0.3)

        # --- Ego view (LiDAR Robot Frame) ---
        self.ax_ego.set_title("LiDAR (Robot Frame)", fontsize=10)
        self.ego_robot = patches.Rectangle((-0.4, -0.4), 0.8, 0.8, fc='white', ec='black')
        self.ax_ego.add_patch(self.ego_robot)
        self.ego_arrow = self.ax_ego.arrow(
            0, 0, ARROW_DIR[0], ARROW_DIR[1], width=0.07, color='red'
        )
        self.sc_ego = self.ax_ego.scatter([], [], s=6, c='tab:blue')

        # --- Occupancy Grid Map view ---
        self.ax_map.set_title("Occupancy Grid Map (Click to set Goal)", fontsize=10)
        self.map_img = self.ax_map.imshow(
            self.grid_map.get_probability_map(),
            cmap='gray_r',
            origin='lower',
            extent=[self.grid_map.x_min, self.grid_map.x_max,
                    self.grid_map.y_min, self.grid_map.y_max],
            vmin=0.0,
            vmax=1.0,
            zorder=1
        )
        (self.map_path_line,) = self.ax_map.plot(
            [], [], 'b-', lw=1.2, label='Estimated Path (EKF+ICP)', zorder=3
        )

        # Vẽ robot trực tiếp trong Occupancy Grid Map theo pose ước lượng
        for part in [robot.robot_body, robot.left_wheel, robot.right_wheel, robot.head_marker]:
            part.set_zorder(5)
            self.ax_map.add_patch(part)

        for arrow in [robot.heading_arrow, robot.left_arrow, robot.right_arrow]:
            arrow.set_zorder(6)
            self.ax_map.add_artist(arrow)

        self.robot.update_graphics(self.ax_map, pose=self.localizer.get_pose())
        self.ax_map.legend(loc='upper right')

        # Embed in Tk
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.draw()

        # Info panel frame below canvas
        self.info_frame = tk.Frame(self.root)
        self.info_frame.pack(fill='x', padx=5, pady=4)

        self.vel_label = tk.Label(self.info_frame, text="Robot linear velocity: 0.00 m/s")
        self.vel_label.grid(row=0, column=0, sticky='w')
        self.wheel_label = tk.Label(self.info_frame, text="Wheel velocities: Left=0.00, Right=0.00")
        self.wheel_label.grid(row=0, column=1, sticky='w', padx=15)
        self.auto_label = tk.Label(self.info_frame, text="Auto mode: OFF")
        self.auto_label.grid(row=0, column=2, sticky='w', padx=15)
        self.mode_label = tk.Label(self.info_frame, text="Map mode: 1. Vẽ map mới (v_max=1.0)")
        self.mode_label.grid(row=0, column=3, sticky='w', padx=15)

        self.dest_label = tk.Label(self.info_frame, text="Destination: None")
        self.dest_label.grid(row=1, column=0, sticky='w')
        self.arrived_label = tk.Label(self.info_frame, text="Destination reached: NO")
        self.arrived_label.grid(row=1, column=1, sticky='w', padx=15)
        self.pose_label = tk.Label(self.info_frame, text="Est Pose: (0.00, 0.00, 0.0°)")
        self.pose_label.grid(row=1, column=2, sticky='w', padx=15)
        self.wall_label = tk.Label(self.info_frame, text="Wall mode: Mềm (l_max=8.0)")
        self.wall_label.grid(row=1, column=3, sticky='w', padx=15)

        # Key bindings & mouse click
        self.root.bind("<KeyPress>", self._on_key)
        self.cid_click = self.fig.canvas.mpl_connect("button_press_event", self._on_click)

        # Animation
        self.ani = FuncAnimation(
            self.fig, self._update, interval=int(self.dt * 1000), blit=False, cache_frame_data=False
        )

        # Control buttons (xếp 2 cụm ngang để không bị che)
        self._create_control_buttons()

    def _create_control_buttons(self):
        container = tk.Frame(self.root)
        container.pack(pady=4)

        # Cụm trái: Điều khiển di chuyển
        nav_frame = tk.Frame(container)
        nav_frame.grid(row=0, column=0, padx=20)

        tk.Button(nav_frame, text="Forward", width=9, command=self._on_forward).grid(row=0, column=1)
        tk.Button(nav_frame, text="Turn Left", width=9, command=self._on_turn_left).grid(row=1, column=0)
        tk.Button(nav_frame, text="Stop", width=9, command=self._on_stop).grid(row=1, column=1)
        tk.Button(nav_frame, text="Turn Right", width=9, command=self._on_turn_right).grid(row=1, column=2)
        tk.Button(nav_frame, text="Backward", width=9, command=self._on_backward).grid(row=2, column=1)
        tk.Button(nav_frame, text="Reset", width=9, command=self._on_reset).grid(row=2, column=2)

        # Cụm phải: Chế độ Map & Chế độ Tường
        mode_frame = tk.Frame(container)
        mode_frame.grid(row=0, column=1, padx=20)

        tk.Button(mode_frame, text="1. New Map (Vẽ mới)", width=20, command=self._on_new_map).grid(row=0, column=0, padx=4, pady=2)
        tk.Button(mode_frame, text="2. Load Map (Chỉ dùng)", width=20, command=self._on_load_map).grid(row=0, column=1, padx=4, pady=2)
        tk.Button(mode_frame, text="Save Map", width=20, command=self._on_save_map).grid(row=1, column=0, columnspan=2, pady=2)
        tk.Button(mode_frame, text="Wall: Mềm (Soft)", width=20, command=self._on_wall_soft).grid(row=2, column=0, padx=4, pady=2)
        tk.Button(mode_frame, text="Wall: Khóa cứng (Lock)", width=20, command=self._on_wall_lock).grid(row=2, column=1, padx=4, pady=2)

    def _on_wall_soft(self):
        self.grid_map.set_wall_mode("soft")
        self.wall_label.config(text="Wall mode: Mềm (l_max=8.0)")
        print("🧱 Chế độ tường: Mềm (l_max=8.0, l_free=-0.25)")

    def _on_wall_lock(self):
        self.grid_map.set_wall_mode("lock")
        self.wall_label.config(text="Wall mode: Khóa cứng (>=3.0)")
        print("🔒 Chế độ tường: Khóa cứng (không xóa ô có log_odds >= 3.0)")

    def _get_local_map_points(self, est_x, est_y):
        rows, cols = np.where(self.grid_map.log_odds > 1.8)
        if rows.size == 0:
            rows, cols = np.where(self.grid_map.log_odds > 0.5)
        if rows.size == 0:
            return np.empty((0, 2))

        ox = self.grid_map.x_min + (cols + 0.5) * self.grid_map.res
        oy = self.grid_map.y_min + (rows + 0.5) * self.grid_map.res

        r_limit = self.lidar_max_range + 2.5
        mask = (ox - est_x) ** 2 + (oy - est_y) ** 2 <= r_limit ** 2
        if not np.any(mask):
            return np.empty((0, 2))

        pts = np.column_stack((ox[mask], oy[mask]))
        if len(pts) > 600:
            idx = np.random.choice(len(pts), 600, replace=False)
            pts = pts[idx]
        return pts

    def _on_new_map(self):
        self.mapping_enabled = True
        self.dwa.max_speed = 1.0
        self.auto_mode = False
        self.destination_reached = False
        self.frame_count = 0
        self.robot.reset()
        self.localizer.reset((0.0, 0.0, 0.0))
        self.x_hist.clear()
        self.y_hist.clear()
        self.grid_map.reset()
        self.map_img.set_data(self.grid_map.get_probability_map())
        self.map_path_line.set_data([], [])
        self.robot.update_graphics(self.ax_map, pose=self.localizer.get_pose())
        self.goal = None
        if self.goal_marker:
            self.goal_marker.remove()
            self.goal_marker = None
        self.mode_label.config(text="Map mode: 1. Vẽ map mới (v_max=1.0)")
        print("🗺️ Chế độ 1: Vẽ map mới (EKF + ICP, v_max=1.0 m/s).")

    def _on_load_map(self):
        filepath = filedialog.askopenfilename(
            title="Chọn file Occupancy Grid Map (.npz)",
            filetypes=[("NumPy Map", "*.npz"), ("All files", "*.*")]
        )
        if not filepath:
            return

        try:
            self.grid_map.load_from_npz(filepath)
        except Exception as e:
            print("⚠️ Lỗi nạp bản đồ:", e)
            return

        self.mapping_enabled = False
        self.dwa.max_speed = 2.0
        self.auto_mode = False
        self.destination_reached = False
        self.robot.reset()
        self.localizer.reset((0.0, 0.0, 0.0))
        self.x_hist.clear()
        self.y_hist.clear()
        self.map_path_line.set_data([], [])
        self.robot.update_graphics(self.ax_map, pose=self.localizer.get_pose())

        self.goal = None
        if self.goal_marker:
            self.goal_marker.remove()
            self.goal_marker = None

        self.map_img.set_extent([
            self.grid_map.x_min, self.grid_map.x_max,
            self.grid_map.y_min, self.grid_map.y_max
        ])
        self.map_img.set_data(self.grid_map.get_probability_map())
        self.ax_map.set_xlim(self.grid_map.x_min, self.grid_map.x_max)
        self.ax_map.set_ylim(self.grid_map.y_min, self.grid_map.y_max)

        filename = os.path.basename(filepath)
        self.mode_label.config(text=f"Map mode: 2. Đã nạp ({filename} - Khóa)")
        print(f"✅ Chế độ 2: Đã nạp bản đồ (EKF + ICP + DWA): {filepath}")

    def _on_forward(self):
        self.auto_mode = False
        self.destination_reached = False
        v, omega = 0.5, 0.0
        L = self.robot.L
        self.robot.v_l = v - (L / 2) * omega
        self.robot.v_r = v + (L / 2) * omega

    def _on_backward(self):
        self.auto_mode = False
        self.destination_reached = False
        v, omega = -0.5, 0.0
        L = self.robot.L
        self.robot.v_l = v - (L / 2) * omega
        self.robot.v_r = v + (L / 2) * omega

    def _on_turn_left(self):
        self.auto_mode = False
        self.destination_reached = False
        v, omega = 0.0, 1.0
        L = self.robot.L
        self.robot.v_l = v - (L / 2) * omega
        self.robot.v_r = v + (L / 2) * omega

    def _on_turn_right(self):
        self.auto_mode = False
        self.destination_reached = False
        v, omega = 0.0, -1.0
        L = self.robot.L
        self.robot.v_l = v - (L / 2) * omega
        self.robot.v_r = v + (L / 2) * omega

    def _on_stop(self):
        self.auto_mode = False
        self.robot.v_l = 0.0
        self.robot.v_r = 0.0

    def _on_reset(self):
        self.auto_mode = False
        self.destination_reached = False
        self.frame_count = 0
        self.robot.reset()
        self.localizer.reset((0.0, 0.0, 0.0))
        self.x_hist.clear()
        self.y_hist.clear()
        self.map_path_line.set_data([], [])
        self.robot.update_graphics(self.ax_map, pose=self.localizer.get_pose())
        self.goal = None
        if self.goal_marker:
            self.goal_marker.remove()
            self.goal_marker = None

        if self.mapping_enabled:
            self.grid_map.reset()
            self.map_img.set_data(self.grid_map.get_probability_map())

    def _update(self, _):
        self.frame_count += 1

        # Lấy pose ước lượng hiện tại từ EKF
        est_x, est_y, est_theta = self.localizer.get_pose()

        # 1. DWA Planner chạy trên pose ước lượng và GridMap
        if self.auto_mode and self.goal is not None:
            xg, yg = self.goal
            dist = np.hypot(xg - est_x, yg - est_y)

            if dist <= self.goal_tolerance:
                print("🎯 Reached goal.")
                self.robot.v_l = 0.0
                self.robot.v_r = 0.0
                self.auto_mode = False
                self.destination_reached = True
                if self.goal_marker:
                    self.goal_marker.remove()
                    self.goal_marker = None
            else:
                try:
                    v_l, v_r = self.dwa.plan(self.goal, pose=(est_x, est_y, est_theta))
                    self.robot.v_l = float(v_l)
                    self.robot.v_r = float(v_r)
                except Exception as e:
                    print("⚠️ DWA step error:", e)
                    self.robot.v_l = 0.0
                    self.robot.v_r = 0.0

        # 2. Mô phỏng chuyển động vật lý & đọc Odometry nhiễu
        dx_odom, dy_odom, dtheta_odom = self.robot.get_odometry_increment(self.dt)
        self.robot.update_pose(self.dt)

        # 3. EKF Predict bằng Odometry nhiễu
        self.localizer.predict(dx_odom, dy_odom, dtheta_odom)
        est_x, est_y, est_theta = self.localizer.get_pose()

        # 4. Giả lập LiDAR -> chuyển về hệ tọa độ cục bộ robot
        pts_ego = np.empty((0, 2))
        free_ego = np.empty((0, 2))
        if self.lidar_func:
            theta_scan = self.robot.theta + self.lidar_offset_rad
            pts_w_raw, free_w_raw = self.lidar_func(
                self.robot.x, self.robot.y, theta_scan, self.lidar_obstacles,
                max_range=self.lidar_max_range,
                num_beams=self.lidar_num_beams,
                noise_std=self.lidar_noise,
                return_free=True,
            )
            if pts_w_raw.size:
                pts_ego = self._world_to_ego(pts_w_raw)
            if free_w_raw.size:
                free_ego = self._world_to_ego(free_w_raw)

        # 5. EKF Update bằng ICP (có ngưỡng từ chối bước nhảy lớn)
        if len(pts_ego) >= self.localizer.min_inliers:
            map_pts = self._get_local_map_points(est_x, est_y)
            if len(map_pts) >= self.localizer.min_inliers:
                self.localizer.update(pts_ego, map_pts, distance_threshold=0.8)
                est_x, est_y, est_theta = self.localizer.get_pose()

        # 6. Hiển thị LiDAR (hệ tọa độ Robot)
        if pts_ego.size:
            if ROTATE_EGO_VIEW_CCW_90:
                pts_plot = np.column_stack((-pts_ego[:, 1], pts_ego[:, 0]))
            else:
                pts_plot = pts_ego
            self.sc_ego.set_offsets(pts_plot)
        else:
            self.sc_ego.set_offsets(np.empty((0, 2)))

        # 7. Cập nhật Occupancy Grid Map (tránh tích lũy nhiễu quá dày khi đứng yên)
        is_moving = (abs(self.robot.v_l) > 1e-3) or (abs(self.robot.v_r) > 1e-3)
        if self.mapping_enabled and (is_moving or self.frame_count <= 5):
            if pts_ego.size or free_ego.size:
                pts_est_map = self._ego_to_map(pts_ego, est_x, est_y, est_theta)
                free_est_map = self._ego_to_map(free_ego, est_x, est_y, est_theta)
                self.grid_map.update(est_x, est_y, pts_est_map, free_est_map)
                if self.frame_count % 2 == 0 or self.frame_count <= 5:
                    self.map_img.set_data(self.grid_map.get_probability_map())

        # 8. Vẽ robot và quỹ đạo theo pose EKF
        self.x_hist.append(est_x)
        self.y_hist.append(est_y)
        self.map_path_line.set_data(self.x_hist, self.y_hist)
        self.robot.update_graphics(self.ax_map, pose=(est_x, est_y, est_theta))

        # 9. Cập nhật thông tin giao diện
        linear_velocity = (self.robot.v_l + self.robot.v_r) / 2.0
        self.vel_label.config(text=f"Robot linear velocity: {linear_velocity:.2f} m/s")
        self.wheel_label.config(
            text=f"Wheel velocities: Left={self.robot.v_l:.2f}, Right={self.robot.v_r:.2f}"
        )
        self.auto_label.config(text=f"Auto mode: {'ON' if self.auto_mode else 'OFF'}")
        self.pose_label.config(
            text=f"Est Pose: ({est_x:.2f}, {est_y:.2f}, {np.rad2deg(est_theta):.1f}°)"
        )
        if self.goal is not None:
            self.dest_label.config(text=f"Destination: ({self.goal[0]:.2f}, {self.goal[1]:.2f})")
        else:
            self.dest_label.config(text="Destination: None")
        self.arrived_label.config(
            text=f"Destination reached: {'YES' if self.destination_reached else 'NO'}"
        )

    def _world_to_ego(self, pts_world):
        dx = pts_world[:, 0] - self.robot.x
        dy = pts_world[:, 1] - self.robot.y
        c, s = np.cos(-self.robot.theta), np.sin(-self.robot.theta)
        x_ego = c * dx - s * dy
        y_ego = s * dx + c * dy
        return np.column_stack((x_ego, y_ego))

    def _ego_to_map(self, pts_ego, x, y, theta):
        if pts_ego.size == 0:
            return np.empty((0, 2))
        c, s = np.cos(theta), np.sin(theta)
        xm = c * pts_ego[:, 0] - s * pts_ego[:, 1] + x
        ym = s * pts_ego[:, 0] + c * pts_ego[:, 1] + y
        return np.column_stack((xm, ym))

    def _on_key(self, event):
        step_lin = 0.5
        step_ang = np.deg2rad(15)
        ch = event.char.lower()

        if ch == 'w':
            self.auto_mode = False
            self.destination_reached = False
            self.robot.x += step_lin * np.cos(self.robot.theta)
            self.robot.y += step_lin * np.sin(self.robot.theta)
            self.localizer.predict(step_lin, 0.0, 0.0)
        elif ch == 's':
            self.auto_mode = False
            self.destination_reached = False
            self.robot.x -= step_lin * np.cos(self.robot.theta)
            self.robot.y -= step_lin * np.sin(self.robot.theta)
            self.localizer.predict(-step_lin, 0.0, 0.0)
        elif ch == 'a':
            self.auto_mode = False
            self.destination_reached = False
            self.robot.theta += step_ang
            self.localizer.predict(0.0, 0.0, step_ang)
        elif ch == 'd':
            self.auto_mode = False
            self.destination_reached = False
            self.robot.theta -= step_ang
            self.localizer.predict(0.0, 0.0, -step_ang)
        elif ch == 'r':
            self._on_reset()
        elif ch == 'h':
            self.safety_margin += 0.05
            self.dwa.safety_margin = self.safety_margin
            print(f"[DWA] safety_margin = {self.safety_margin:.2f} m")
        elif ch == 'j':
            self.safety_margin = max(0.0, self.safety_margin - 0.05)
            self.dwa.safety_margin = self.safety_margin
            print(f"[DWA] safety_margin = {self.safety_margin:.2f} m")

    def _on_click(self, event):
        if event.inaxes != self.ax_map or event.xdata is None or event.ydata is None:
            return
        self.goal = (event.xdata, event.ydata)
        self.auto_mode = True
        self.destination_reached = False
        if self.goal_marker:
            self.goal_marker.remove()
        self.goal_marker = self.ax_map.plot(
            self.goal[0], self.goal[1], 'r*', ms=9, zorder=7
        )[0]

    def _on_save_map(self):
        i = 1
        while os.path.exists(f"grid_map_{i}.npz"):
            i += 1
        filename = f"grid_map_{i}.npz"
        np.savez(
            filename,
            grid=self.grid_map.get_probability_map(),
            resolution=self.grid_map.res,
            bounds=np.array([
                self.grid_map.x_min, self.grid_map.x_max,
                self.grid_map.y_min, self.grid_map.y_max
            ])
        )
        print(f"✅ Đã lưu Occupancy Grid Map: {filename}")
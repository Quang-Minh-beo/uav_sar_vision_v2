# Kalman.py
import numpy as np


class EKF_Pose:
    """
    Extended Kalman Filter (EKF) cho pose robot 2D: state = [x, y, theta]^T.
    - Predict: dùng odometry cục bộ (dx, dy, dtheta).
    - Update: dùng pose đo được từ ICP (z_x, z_y, z_theta).
    """
    def __init__(self, initial_pose=(0.0, 0.0, 0.0)):
        self.state = np.array(initial_pose, dtype=float)
        self.P = np.diag([1e-4, 1e-4, 1e-4])

        # Tăng bất định góc của Odometry, giảm nhiễu đo góc của ICP
        self.q_xy = 0.03
        self.q_theta = np.deg2rad(4.0)
        self.R_base = np.diag([0.03 ** 2, 0.03 ** 2, np.deg2rad(0.8) ** 2])

    @staticmethod
    def _wrap_angle(angle):
        return (angle + np.pi) % (2.0 * np.pi) - np.pi

    def reset(self, initial_pose=(0.0, 0.0, 0.0)):
        self.state = np.array(initial_pose, dtype=float)
        self.P = np.diag([1e-4, 1e-4, 1e-4])

    def predict(self, dx, dy, dtheta):
        x, y, theta = self.state
        c, s = np.cos(theta), np.sin(theta)

        # Mô hình chuyển động phi tuyến
        x_new = x + dx * c - dy * s
        y_new = y + dx * s + dy * c
        theta_new = self._wrap_angle(theta + dtheta)
        self.state = np.array([x_new, y_new, theta_new], dtype=float)

        # Jacobian F của mô hình chuyển động theo [x, y, theta]
        F = np.array([
            [1.0, 0.0, -dx * s - dy * c],
            [0.0, 1.0,  dx * c - dy * s],
            [0.0, 0.0,  1.0]
        ], dtype=float)

        # Nhiễu quá trình tỷ lệ với quãng đường di chuyển (đứng yên -> không tăng bất định)
        dist = np.hypot(dx, dy)
        rot = abs(dtheta)
        if dist < 1e-6 and rot < 1e-6:
            return

        q_pos = (self.q_xy * dist + 0.002) ** 2
        q_ang = (self.q_theta * (dist + rot) + np.deg2rad(0.2)) ** 2
        Q = np.diag([q_pos, q_pos, q_ang])

        self.P = F @ self.P @ F.T + Q

    def update(self, z_x, z_y, z_theta, error_scale=1.0):
        """Hợp nhất pose đo từ ICP vào EKF. error_scale lớn -> giảm độ tin cậy vào ICP."""
        z = np.array([z_x, z_y, z_theta], dtype=float)

        # Sai lệch đo lường (innovation) với chuẩn hóa góc
        y_innov = z - self.state
        y_innov[2] = self._wrap_angle(y_innov[2])

        # Ma trận quan sát H = I_3
        R = self.R_base * max(1.0, float(error_scale))
        S = self.P + R
        K = self.P @ np.linalg.inv(S)

        self.state = self.state + K @ y_innov
        self.state[2] = self._wrap_angle(self.state[2])

        # Cập nhật hiệp phương sai dạng Joseph để đảm bảo ổn định số học
        I_KH = np.eye(3) - K
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

    def get_pose(self):
        return float(self.state[0]), float(self.state[1]), float(self.state[2])
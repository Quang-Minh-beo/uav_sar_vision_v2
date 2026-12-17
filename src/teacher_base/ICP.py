# ICP.py
import numpy as np
from Kalman import EKF_Pose


def icp(A, B, max_iterations=20, tolerance=1e-4, distance_threshold=0.8):
    """
    ICP dùng NumPy thuần. Căn chỉnh point cloud nguồn A về đích B.
    Trả về: (R_total, t_total, mean_error, inlier_ratio, num_valid)
    """
    src = A.copy()
    dst = B.copy()

    R_total = np.eye(2)
    t_total = np.zeros(2)
    prev_error = float('inf')
    mean_error = float('inf')
    num_valid = 0
    inlier_ratio = 0.0

    for _ in range(max_iterations):
        diff = src[:, np.newaxis, :] - dst[np.newaxis, :, :]
        distances = np.linalg.norm(diff, axis=2)
        indices = np.argmin(distances, axis=1)
        min_dists = distances[np.arange(len(src)), indices]

        valid = min_dists < distance_threshold
        num_valid = int(np.sum(valid))
        inlier_ratio = num_valid / max(1, len(src))

        if num_valid < 5:
            break

        src_valid = src[valid]
        dst_valid = dst[indices[valid]]

        centroid_src = np.mean(src_valid, axis=0)
        centroid_dst = np.mean(dst_valid, axis=0)

        src_centered = src_valid - centroid_src
        dst_centered = dst_valid - centroid_dst

        H = src_centered.T @ dst_centered
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[1, :] *= -1
            R = Vt.T @ U.T

        t = centroid_dst - R @ centroid_src

        src = (R @ src.T).T + t
        R_total = R @ R_total
        t_total = R @ t_total + t

        mean_error = float(np.mean(min_dists[valid]))
        if abs(prev_error - mean_error) < tolerance:
            break
        prev_error = mean_error

    return R_total, t_total, mean_error, inlier_ratio, num_valid


class ICP_Localizer:
    def __init__(self, initial_pose=(0.0, 0.0, 0.0)):
        self.ekf = EKF_Pose(initial_pose)

        # Ngưỡng lọc chất lượng ICP & từ chối bước nhảy lớn
        self.min_inliers = 15
        self.min_inlier_ratio = 0.35
        self.max_mean_error = 0.25        # mét
        self.max_trans_jump = 0.35        # mét / frame
        self.max_rot_jump = np.deg2rad(12.0)  # rad / frame

    def reset(self, initial_pose=(0.0, 0.0, 0.0)):
        self.ekf.reset(initial_pose)

    def predict(self, dx, dy, dtheta):
        self.ekf.predict(dx, dy, dtheta)

    def update(self, scan_ego, map_points, distance_threshold=0.8):
        """Chạy ICP, kiểm tra ngưỡng an toàn rồi hợp nhất vào EKF."""
        if len(scan_ego) < self.min_inliers or len(map_points) < self.min_inliers:
            return False

        x_est, y_est, theta_est = self.ekf.get_pose()
        c, s = np.cos(theta_est), np.sin(theta_est)
        R_est = np.array([[c, -s], [s, c]])
        p_est = np.array([x_est, y_est])

        scan_world = (R_est @ scan_ego.T).T + p_est
        R_icp, t_icp, mean_err, inlier_ratio, num_valid = icp(
            scan_world, map_points, distance_threshold=distance_threshold
        )

        # 1. Từ chối nếu quá ít điểm khớp hoặc sai số trung bình lớn
        if num_valid < self.min_inliers or inlier_ratio < self.min_inlier_ratio:
            return False
        if mean_err > self.max_mean_error:
            return False

        # 2. Tính pose đo được từ ICP
        p_meas = R_icp @ p_est + t_icp
        delta_theta = float(np.arctan2(R_icp[1, 0], R_icp[0, 0]))
        trans_jump = float(np.hypot(p_meas[0] - x_est, p_meas[1] - y_est))

        # 3. Từ chối bước nhảy lớn bất thường (outlier / hiệu ứng hành lang)
        if trans_jump > self.max_trans_jump or abs(delta_theta) > self.max_rot_jump:
            return False

        # 4. Hợp nhất vào EKF với trọng số thích nghi theo sai số ICP
        z_theta = (theta_est + delta_theta + np.pi) % (2.0 * np.pi) - np.pi
        error_scale = (mean_err / 0.05) ** 2
        self.ekf.update(p_meas[0], p_meas[1], z_theta, error_scale=error_scale)
        return True

    def get_pose(self):
        return self.ekf.get_pose()
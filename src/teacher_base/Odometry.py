import numpy as np

class Odometry:
    def __init__(self, L, x0=0.0, y0=0.0, theta0=0.0, noise_std=0.0):
        self.L = L
        self.x = x0
        self.y = y0
        self.theta = theta0
        self.noise_std = noise_std  # standard deviation for noisy odometry

    def update(self, v_l, v_r, dt):
        """Correct odometry update"""
        v = (v_l + v_r)/2
        omega = (v_r - v_l)/self.L
        self.x += v * np.cos(self.theta) * dt
        self.y += v * np.sin(self.theta) * dt
        self.theta += omega * dt
        self.theta = (self.theta + np.pi) % (2*np.pi) - np.pi
        return self.x, self.y

    def update_noisy(self, v_l, v_r, dt):
        """Noisy odometry update"""
        # Add Gaussian noise to wheel velocities
        noisy_v_l = v_l + np.random.normal(0, self.noise_std)
        noisy_v_r = v_r + np.random.normal(0, self.noise_std)

        v = (noisy_v_l + noisy_v_r)/2
        omega = (noisy_v_r - noisy_v_l)/self.L

        self.x += v * np.cos(self.theta) * dt
        self.y += v * np.sin(self.theta) * dt
        self.theta += omega * dt
        self.theta = (self.theta + np.pi) % (2*np.pi) - np.pi
        return self.x, self.y

    def reset(self, x0=0.0, y0=0.0, theta0=0.0):
        self.x = x0
        self.y = y0
        self.theta = theta0

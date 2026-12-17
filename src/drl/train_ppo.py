"""
PPO + Hybrid ANN-DWA Trainer inherited and upgraded from Updated_Files_for_DRL/train_ppo_numpy.py.
Supports:
- Pure PPO
- Hybrid PPO + DWA Safety Shield
- DWA Behavior-Cloning Warm-Start + Hybrid PPO
- Balanced (NavigationReward) & Fast (FastNavigationReward) rewards
- Both CLI (headless) and TrainerGUI (Tkinter)
"""
import json
import math
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np

from src.teacher_base.lidar import simulate_lidar
from src.drl.nav_env import NavEnv
from src.drl.reward_fn import FastNavigationReward, NavigationReward
from src.drl.state_action import StateActionCodec
from src.planning.dwa_planner import EnhancedDWAPlanner


def _orthogonal_init(in_dim, out_dim, rng, scale=1.0):
    raw = rng.standard_normal((in_dim, out_dim))
    if in_dim >= out_dim:
        q, _ = np.linalg.qr(raw)
        w = q[:, :out_dim]
    else:
        q, _ = np.linalg.qr(raw.T)
        w = q[:, :in_dim].T
    return (w * scale).astype(np.float32)


class ActorCriticNumPy:
    """
    Mạng Actor-Critic 2 lớp ẩn thuần NumPy:
    - Actor: state -> h1 (tanh) -> h2 (tanh) -> mu (tanh), log_std học được
    - Critic: state -> h1 (tanh) -> h2 (tanh) -> V(s)
    """

    def __init__(self, state_dim, action_dim=2, hidden_dim=128, init_log_std=-0.5, seed=42):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        rng = np.random.default_rng(seed)

        self.w1 = _orthogonal_init(self.state_dim, self.hidden_dim, rng, scale=np.sqrt(2.0))
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float32)
        self.w2 = _orthogonal_init(self.hidden_dim, self.hidden_dim, rng, scale=np.sqrt(2.0))
        self.b2 = np.zeros(self.hidden_dim, dtype=np.float32)
        self.w_mu = _orthogonal_init(self.hidden_dim, self.action_dim, rng, scale=0.05)
        self.b_mu = np.zeros(self.action_dim, dtype=np.float32)
        self.log_std = np.full(self.action_dim, float(init_log_std), dtype=np.float32)

        self.vw1 = _orthogonal_init(self.state_dim, self.hidden_dim, rng, scale=np.sqrt(2.0))
        self.vb1 = np.zeros(self.hidden_dim, dtype=np.float32)
        self.vw2 = _orthogonal_init(self.hidden_dim, self.hidden_dim, rng, scale=np.sqrt(2.0))
        self.vb2 = np.zeros(self.hidden_dim, dtype=np.float32)
        self.vw_out = _orthogonal_init(self.hidden_dim, 1, rng, scale=1.0)
        self.vb_out = np.zeros(1, dtype=np.float32)

    def forward_actor(self, x):
        z1 = x @ self.w1 + self.b1
        h1 = np.tanh(z1)
        z2 = h1 @ self.w2 + self.b2
        h2 = np.tanh(z2)
        z_mu = h2 @ self.w_mu + self.b_mu
        mu = np.tanh(z_mu)
        return mu, (x, h1, h2, mu)

    def act(self, state, deterministic=False, rng=None):
        x = np.asarray(state, dtype=np.float32).reshape(1, -1)
        mu, _ = self.forward_actor(x)
        mu_1d = mu[0]
        std = np.exp(np.clip(self.log_std, -2.5, 0.5))

        if deterministic:
            action = np.clip(mu_1d, -1.0, 1.0)
            log_prob = 0.0
        else:
            if rng is None:
                rng = np.random.default_rng()
            eps = rng.standard_normal(self.action_dim).astype(np.float32)
            raw_a = mu_1d + std * eps
            action = np.clip(raw_a, -1.0, 1.0)
            diff = (raw_a - mu_1d) / std
            log_prob = -0.5 * np.sum(diff ** 2 + 2.0 * self.log_std + np.log(2.0 * np.pi))

        val, _ = self.forward_critic(x)
        return action.astype(np.float32), float(log_prob), float(val[0, 0])

    def act_deterministic(self, state):
        x = np.asarray(state, dtype=np.float32).reshape(1, -1)
        h1 = np.tanh(x @ self.w1 + self.b1)
        h2 = np.tanh(h1 @ self.w2 + self.b2)
        mu = np.tanh(h2 @ self.w_mu + self.b_mu)
        return np.clip(mu[0], -1.0, 1.0).astype(np.float32)

    def forward_critic(self, x):
        h1 = np.tanh(x @ self.vw1 + self.vb1)
        h2 = np.tanh(h1 @ self.vw2 + self.vb2)
        val = h2 @ self.vw_out + self.vb_out
        return val, (x, h1, h2)

    def supervised_step(self, states, target_actions, lr=3e-3, max_grad_norm=1.0):
        """One mini-batch MSE imitation step for DWA warm-start."""
        mu, (x, h1, h2, _) = self.forward_actor(states)
        err = mu - target_actions
        loss = float(0.5 * np.mean(err ** 2))
        d_mu = err / max(len(states), 1)

        dz_mu = d_mu * (1.0 - mu ** 2)
        dw_mu = h2.T @ dz_mu
        db_mu = np.sum(dz_mu, axis=0)

        dh2 = dz_mu @ self.w_mu.T
        dz2 = dh2 * (1.0 - h2 ** 2)
        dw2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)

        dh1 = dz2 @ self.w2.T
        dz1 = dh1 * (1.0 - h1 ** 2)
        dw1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        grads = {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2, "w_mu": dw_mu, "b_mu": db_mu}
        norm = np.sqrt(sum(np.sum(g ** 2) for g in grads.values()))
        if norm > max_grad_norm:
            scale = max_grad_norm / (norm + 1e-8)
            for k in grads:
                grads[k] *= scale

        self.w1 -= lr * grads["w1"]
        self.b1 -= lr * grads["b1"]
        self.w2 -= lr * grads["w2"]
        self.b2 -= lr * grads["b2"]
        self.w_mu -= lr * grads["w_mu"]
        self.b_mu -= lr * grads["b_mu"]
        return loss

    def _log_prob_and_grad_mu(self, states, actions, old_log_probs, advantages, clip_eps=0.2):
        mu, cache = self.forward_actor(states)
        x, h1, h2, _ = cache
        std = np.exp(np.clip(self.log_std, -2.5, 0.5))
        var = std ** 2

        diff = actions - mu
        log_prob = -0.5 * np.sum((diff ** 2) / var + 2.0 * self.log_std + np.log(2.0 * np.pi), axis=1)
        ratio = np.exp(np.clip(log_prob - old_log_probs, -10.0, 10.0))

        surr1 = ratio * advantages
        surr2 = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
        unclipped_mask = (surr1 <= surr2).astype(np.float32)

        dL_dlogp = -(unclipped_mask * advantages * ratio) / max(len(states), 1)
        dL_dmu = dL_dlogp[:, None] * (diff / var[None, :])
        dL_dlog_std = np.sum(dL_dlogp[:, None] * ((diff ** 2) / var[None, :] - 1.0), axis=0)

        dz_mu = dL_dmu * (1.0 - mu ** 2)
        dw_mu = h2.T @ dz_mu
        db_mu = np.sum(dz_mu, axis=0)

        dh2 = dz_mu @ self.w_mu.T
        dz2 = dh2 * (1.0 - h2 ** 2)
        dw2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)

        dh1 = dz2 @ self.w2.T
        dz1 = dh1 * (1.0 - h1 ** 2)
        dw1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        grads = {
            "w1": dw1, "b1": db1,
            "w2": dw2, "b2": db2,
            "w_mu": dw_mu, "b_mu": db_mu,
            "log_std": dL_dlog_std,
        }
        loss = float(-np.mean(np.minimum(surr1, surr2)))
        return loss, grads

    def _critic_loss_and_grads(self, states, returns):
        preds, (x, h1, h2) = self.forward_critic(states)
        err = preds - returns[:, None]
        loss = float(0.5 * np.mean(err ** 2))

        d_pred = err / max(len(states), 1)
        dw_out = h2.T @ d_pred
        db_out = np.sum(d_pred, axis=0)

        dh2 = d_pred @ self.vw_out.T
        dz2 = dh2 * (1.0 - h2 ** 2)
        dw2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)

        dh1 = dz2 @ self.vw2.T
        dz1 = dh1 * (1.0 - h1 ** 2)
        dw1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        grads = {
            "vw1": dw1, "vb1": db1,
            "vw2": dw2, "vb2": db2,
            "vw_out": dw_out, "vb_out": db_out,
        }
        return loss, grads

    def update_ppo(
        self,
        states,
        actions,
        old_log_probs,
        returns,
        advantages,
        epochs=5,
        batch_size=64,
        lr_actor=2e-4,
        lr_critic=8e-4,
        clip_eps=0.2,
        max_grad_norm=0.5,
        rng=None,
    ):
        if rng is None:
            rng = np.random.default_rng()

        adv = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)
        n = len(states)

        for _ in range(epochs):
            idx = rng.permutation(n)
            for start in range(0, n, batch_size):
                mb = idx[start:start + batch_size]
                if len(mb) == 0:
                    continue

                _, a_grads = self._log_prob_and_grad_mu(
                    states[mb], actions[mb], old_log_probs[mb], adv[mb], clip_eps=clip_eps
                )
                _, c_grads = self._critic_loss_and_grads(states[mb], returns[mb])

                a_norm = np.sqrt(sum(np.sum(g ** 2) for g in a_grads.values()))
                if a_norm > max_grad_norm:
                    scale = max_grad_norm / (a_norm + 1e-8)
                    for k in a_grads:
                        a_grads[k] *= scale

                c_norm = np.sqrt(sum(np.sum(g ** 2) for g in c_grads.values()))
                if c_norm > max_grad_norm:
                    scale = max_grad_norm / (c_norm + 1e-8)
                    for k in c_grads:
                        c_grads[k] *= scale

                self.w1 -= lr_actor * a_grads["w1"]
                self.b1 -= lr_actor * a_grads["b1"]
                self.w2 -= lr_actor * a_grads["w2"]
                self.b2 -= lr_actor * a_grads["b2"]
                self.w_mu -= lr_actor * a_grads["w_mu"]
                self.b_mu -= lr_actor * a_grads["b_mu"]
                self.log_std = np.clip(self.log_std - lr_actor * a_grads["log_std"], -2.2, 0.2)

                self.vw1 -= lr_critic * c_grads["vw1"]
                self.vb1 -= lr_critic * c_grads["vb1"]
                self.vw2 -= lr_critic * c_grads["vw2"]
                self.vb2 -= lr_critic * c_grads["vb2"]
                self.vw_out -= lr_critic * c_grads["vw_out"]
                self.vb_out -= lr_critic * c_grads["vb_out"]

    def save_checkpoint(self, filepath):
        if not filepath.lower().endswith(".npz"):
            filepath = filepath + ".npz"
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        np.savez(
            filepath,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            w_mu=self.w_mu,
            b_mu=self.b_mu,
            log_std=self.log_std,
            vw1=self.vw1,
            vb1=self.vb1,
            vw2=self.vw2,
            vb2=self.vb2,
            vw_out=self.vw_out,
            vb_out=self.vb_out,
            state_dim=np.array([self.state_dim], dtype=np.int32),
            action_dim=np.array([self.action_dim], dtype=np.int32),
            hidden_dim=np.array([self.hidden_dim], dtype=np.int32),
        )
        return filepath

    def load_checkpoint(self, filepath):
        if not os.path.exists(filepath) and os.path.exists(filepath + ".npz"):
            filepath = filepath + ".npz"
        data = np.load(filepath)

        w1 = np.asarray(data["w1"], dtype=np.float32)
        b1 = np.asarray(data["b1"], dtype=np.float32)
        w2 = np.asarray(data["w2"], dtype=np.float32)
        b2 = np.asarray(data["b2"], dtype=np.float32)
        w_mu = np.asarray(data["w_mu"], dtype=np.float32)
        b_mu = np.asarray(data["b_mu"], dtype=np.float32)

        if w1.shape != self.w1.shape or w_mu.shape != self.w_mu.shape:
            raise ValueError(
                f"Kích thước mạng không khớp: model hiện tại {self.w1.shape} vs file {w1.shape}"
            )

        self.w1, self.b1 = w1, b1
        self.w2, self.b2 = w2, b2
        self.w_mu, self.b_mu = w_mu, b_mu

        if "log_std" in data:
            self.log_std = np.asarray(data["log_std"], dtype=np.float32).copy()
        if "vw1" in data and np.asarray(data["vw1"]).shape == self.vw1.shape:
            self.vw1 = np.asarray(data["vw1"], dtype=np.float32)
            self.vb1 = np.asarray(data["vb1"], dtype=np.float32)
            self.vw2 = np.asarray(data["vw2"], dtype=np.float32)
            self.vb2 = np.asarray(data["vb2"], dtype=np.float32)
            self.vw_out = np.asarray(data["vw_out"], dtype=np.float32)
            self.vb_out = np.asarray(data["vb_out"], dtype=np.float32)

        return filepath


def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(n)):
        next_val = last_value if t == n - 1 else values[t + 1]
        next_non_terminal = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        gae = delta + gamma * lam * next_non_terminal * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def _extract_raw_from_reset_or_step(ret_val, env, codec, pts_ego):
    if isinstance(ret_val, np.ndarray):
        return ret_val
    if isinstance(ret_val, dict):
        return codec.encode_state(ret_val, prev_action=env.prev_action)
    dx = env.goal[0] - env.robot.x
    dy = env.goal[1] - env.robot.y
    raw_obs = {
        "pts_ego": pts_ego,
        "dist_goal": float(np.hypot(dx, dy)),
        "heading_err": float(
            (np.arctan2(dy, dx) - env.robot.theta + np.pi) % (2.0 * np.pi) - np.pi
        ),
        "v": float(env.robot.v),
        "omega": float(env.robot.omega),
    }
    return codec.encode_state(raw_obs, prev_action=env.prev_action)


def _dwa_shield_action(dwa, codec, action, pts_world, goal, robot):
    """
    Check if ANN action is safe under DWA trajectory evaluation.
    If unsafe, return DWA's safest action closest to ANN command and override=True.
    """
    v_ann, w_ann, _, _ = codec.decode_action(action, robot.L)
    x, y, th = robot.x, robot.y, robot.theta

    v_curr = (robot.v_l + robot.v_r) / 2.0
    w_curr = (robot.v_r - robot.v_l) / robot.L
    v_min_dw = max(dwa.min_speed, v_curr - dwa.max_accel * dwa.dt)
    v_max_dw = min(dwa.max_speed, v_curr + dwa.max_accel * dwa.dt)
    w_min_dw = max(-dwa.max_yawrate, w_curr - dwa.max_dyawrate * dwa.dt)
    w_max_dw = min(dwa.max_yawrate, w_curr + dwa.max_dyawrate * dwa.dt)

    v_ann_dw = float(np.clip(v_ann, v_min_dw, v_max_dw))
    w_ann_dw = float(np.clip(w_ann, w_min_dw, w_max_dw))

    if pts_world is not None and len(pts_world) > 0:
        search_r = dwa.max_speed * dwa.predict_time + dwa.robot_radius + dwa.safety_margin + 1.5
        mask = (pts_world[:, 0] - x) ** 2 + (pts_world[:, 1] - y) ** 2 <= search_r ** 2
        obs_pts = pts_world[mask] if np.any(mask) else np.empty((0, 2))
    else:
        obs_pts = np.empty((0, 2))
    rects, circles = np.empty((0, 4)), np.empty((0, 3))

    traj_ann = dwa.generate_trajectory(x, y, th, v_ann_dw, w_ann_dw)
    dist_cost_ann = dwa.calc_obstacle_cost(traj_ann, rects, circles, obs_pts)
    if dist_cost_ann > 0.0 and (abs(v_ann_dw) > 1e-3 or abs(w_ann_dw) > 1e-3):
        return action, False

    # Override via DWA search
    best_score = -np.inf
    best_v, best_w = 0.0, 0.0
    found = False
    for v in np.arange(v_min_dw, v_max_dw + 1e-9, dwa.v_sample_res):
        for w in np.arange(w_min_dw, w_max_dw + 1e-9, dwa.w_sample_res):
            if abs(v) < 1e-3 and abs(w) < 1e-3:
                continue
            traj = dwa.generate_trajectory(x, y, th, v, w)
            dc = dwa.calc_obstacle_cost(traj, rects, circles, obs_pts)
            if dc <= 0.0:
                continue
            gc = dwa.calc_to_goal_cost(traj, goal)
            vc = abs(v) if v >= 0 else -0.5 * abs(v)
            dev = (v - v_ann) ** 2 + 0.5 * (w - w_ann) ** 2
            score = dwa.alpha * gc + dwa.beta * dc + dwa.gamma * vc - 0.35 * dev
            if score > best_score:
                best_score = score
                best_v, best_w = float(v), float(w)
                found = True

    if not found:
        return codec.encode_action(0.0, 0.0), True
    return codec.encode_action(best_v, best_w), True


def supervised_warmstart(
    agent,
    env,
    codec,
    num_samples=2000,
    epochs=25,
    batch_size=64,
    lr=4e-3,
    seed=42,
    log_fn=print,
    stop_event=None,
):
    """Collect expert demonstrations from EnhancedDWAPlanner and pre-train Actor."""
    rng = np.random.default_rng(seed)
    dwa = EnhancedDWAPlanner(env.robot, dt=env.dt, predict_time=1.8, safety_margin=0.35)
    dwa.max_speed = codec.v_max
    dwa.min_speed = codec.v_min
    dwa.max_yawrate = codec.omega_max
    dwa.max_accel = 2.0
    dwa.max_dyawrate = 4.0
    dwa.v_sample_res = 0.15
    dwa.w_sample_res = 0.25

    states_buf = []
    actions_buf = []

    rst = env.reset()
    pts_ego = rst["pts_ego"]
    state = _extract_raw_from_reset_or_step(rst, env, codec, pts_ego)
    pts_w = simulate_lidar(
        env.robot.x, env.robot.y, env.robot.theta,
        env._get_all_lidar_obstacles(),
        max_range=env.lidar_max_range, num_beams=env.lidar_num_beams,
        noise_std=0.0, return_free=False,
    )

    while len(states_buf) < num_samples:
        if stop_event is not None and stop_event.is_set():
            break
        vl, vr, _, is_safe = dwa.plan_with_lidar(
            goal=env.goal,
            pose=(env.robot.x, env.robot.y, env.robot.theta),
            lidar_points_world=pts_w,
        )
        v_cmd = (vl + vr) / 2.0
        w_cmd = (vr - vl) / env.robot.L
        expert_action = codec.encode_action(v_cmd, w_cmd)

        if is_safe and v_cmd >= 0.20:
            states_buf.append(state)
            actions_buf.append(expert_action)

        env.steps += 1
        env.robot.v_l = vl
        env.robot.v_r = vr
        env.robot.update_pose(env.dt)
        for d in env.dynamic_obs:
            d.step(env.dt)

        pts_w = simulate_lidar(
            env.robot.x, env.robot.y, env.robot.theta,
            env._get_all_lidar_obstacles(),
            max_range=env.lidar_max_range, num_beams=env.lidar_num_beams,
            noise_std=env.lidar_noise, return_free=False,
        )
        pts_ego = env._world_to_ego(pts_w)
        collided, _ = env._check_collision(pts_ego)
        curr_dist = float(math.hypot(env.goal[0] - env.robot.x, env.goal[1] - env.robot.y))
        reached = curr_dist <= env.goal_tolerance
        timeout = env.steps >= env.max_steps

        env.prev_action = expert_action.copy()
        if collided or reached or timeout:
            rst = env.reset()
            pts_ego = rst["pts_ego"]
            state = _extract_raw_from_reset_or_step(rst, env, codec, pts_ego)
            pts_w = simulate_lidar(
                env.robot.x, env.robot.y, env.robot.theta,
                env._get_all_lidar_obstacles(),
                max_range=env.lidar_max_range, num_beams=env.lidar_num_beams,
                noise_std=0.0, return_free=False,
            )
        else:
            state = _extract_raw_from_reset_or_step(None, env, codec, pts_ego)

    if len(states_buf) < 32:
        log_fn("⚠️ Không đủ mẫu DWA cho warm-start.")
        return

    S = np.asarray(states_buf, dtype=np.float32)
    A = np.asarray(actions_buf, dtype=np.float32)
    n = len(S)
    last_loss = 0.0
    for _ in range(epochs):
        idx = rng.permutation(n)
        losses = []
        for start in range(0, n, batch_size):
            mb = idx[start:start + batch_size]
            losses.append(agent.supervised_step(S[mb], A[mb], lr=lr))
        last_loss = float(np.mean(losses))
    log_fn(f"🔥 DWA Warm-Start hoàn tất: {n} mẫu, {epochs} epochs, MSE={last_loss:.4f}")


def train_loop(
    total_updates=60,
    steps_per_update=512,
    save_path="models/hybrid_ann_dwa_weights.npz",
    load_path=None,
    train_mode="warmstart_hybrid",  # "pure_ppo" | "hybrid_shield" | "warmstart_hybrid"
    reward_mode="balanced",         # "balanced" | "fast"
    warmstart_samples=2000,
    num_random_boxes=3,
    num_dynamic_obs=1,
    randomize_layout=True,
    lr_actor=1.5e-4,
    lr_critic=6e-4,
    k_override=0.35,
    seed=42,
    log_fn=print,
    stop_event=None,
    history_path="results/training_history.json",
):
    rng = np.random.default_rng(seed)
    codec = StateActionCodec(
        num_lidar_sectors=24,
        lidar_max_range=12.0,
        goal_norm_dist=25.0,
        v_min=0.0,
        v_max=1.5,
        omega_max=1.5,
        include_prev_action=True,
    )
    reward_fn = FastNavigationReward() if reward_mode == "fast" else NavigationReward(k_override=k_override)

    env = NavEnv(
        dt=0.1,
        L=1.0,
        max_steps=260,
        num_random_boxes=num_random_boxes,
        num_dynamic_obs=num_dynamic_obs,
        randomize_layout=randomize_layout,
        seed=seed,
        lidar_num_beams=72,
    )
    env.codec = codec
    env.reward_fn = reward_fn

    init_std = -0.85 if (train_mode == "warmstart_hybrid" and not load_path) else -0.5
    agent = ActorCriticNumPy(
        state_dim=codec.state_dim,
        action_dim=codec.action_dim,
        hidden_dim=128,
        init_log_std=init_std,
        seed=seed,
    )

    if load_path:
        loaded_file = agent.load_checkpoint(load_path)
        log_fn(f"📂 Đã tải trọng số cũ từ: {os.path.abspath(loaded_file)} (train tiếp)")
    else:
        log_fn(f"🆕 Bắt đầu train mới | Mode={train_mode} | Reward={reward_mode}")
        if train_mode == "warmstart_hybrid" and warmstart_samples > 0:
            supervised_warmstart(
                agent, env, codec,
                num_samples=warmstart_samples,
                epochs=40,
                lr=8e-3,
                seed=seed,
                log_fn=log_fn,
                stop_event=stop_event,
            )

    use_shield = train_mode in ("hybrid_shield", "warmstart_hybrid")
    dwa_shield = EnhancedDWAPlanner(env.robot, dt=env.dt, predict_time=1.5, safety_margin=0.35)
    dwa_shield.max_speed = codec.v_max
    dwa_shield.min_speed = codec.v_min
    dwa_shield.max_yawrate = codec.omega_max
    dwa_shield.v_sample_res = 0.2
    dwa_shield.w_sample_res = 0.3

    rst = env.reset()
    state = _extract_raw_from_reset_or_step(rst, env, codec, rst["pts_ego"])
    t0 = time.perf_counter()
    ep_rewards, ep_success, ep_collision, ep_timeout = [], [], [], []
    history = []
    curr_ep_ret = 0.0
    completed_updates = 0
    best_score = -1e9

    for upd in range(1, total_updates + 1):
        if stop_event is not None and stop_event.is_set():
            log_fn("⏹️ Đã nhận lệnh dừng huấn luyện.")
            break

        buf_s, buf_a, buf_lp, buf_r, buf_d, buf_v = [], [], [], [], [], []
        upd_overrides = 0
        upd_steps = 0

        for _ in range(steps_per_update):
            if stop_event is not None and stop_event.is_set():
                break

            action, log_prob, value = agent.act(state, deterministic=False, rng=rng)
            exec_action = action
            was_overridden = False

            pts_w_curr = simulate_lidar(
                env.robot.x, env.robot.y, env.robot.theta,
                env._get_all_lidar_obstacles(),
                max_range=env.lidar_max_range, num_beams=env.lidar_num_beams,
                noise_std=env.lidar_noise, return_free=False,
            )

            if use_shield:
                exec_action, was_overridden = _dwa_shield_action(
                    dwa_shield, codec, action, pts_w_curr, env.goal, env.robot
                )
                if was_overridden:
                    upd_overrides += 1
                    # Compute log_prob of executed action for PPO ratio consistency
                    x_s = np.asarray(state, dtype=np.float32).reshape(1, -1)
                    mu_s, _ = agent.forward_actor(x_s)
                    std_s = np.exp(np.clip(agent.log_std, -2.5, 0.5))
                    diff_s = (exec_action - mu_s[0]) / std_s
                    log_prob = float(-0.5 * np.sum(diff_s ** 2 + 2.0 * agent.log_std + np.log(2.0 * np.pi)))

            upd_steps += 1
            _, _, v_l, v_r = codec.decode_action(exec_action, env.robot.L)

            prev_dist = env.prev_dist
            prev_action = env.prev_action.copy()

            env.steps += 1
            env.robot.v_l = v_l
            env.robot.v_r = v_r
            env.robot.update_pose(env.dt)
            for d in env.dynamic_obs:
                d.step(env.dt)

            pts_w = simulate_lidar(
                env.robot.x, env.robot.y, env.robot.theta,
                env._get_all_lidar_obstacles(),
                max_range=env.lidar_max_range, num_beams=env.lidar_num_beams,
                noise_std=env.lidar_noise, return_free=False,
            )
            pts_ego = env._world_to_ego(pts_w)
            collided, min_d = env._check_collision(pts_ego)
            curr_dist = float(np.hypot(env.goal[0] - env.robot.x, env.goal[1] - env.robot.y))
            reached = curr_dist <= env.goal_tolerance
            timeout = env.steps >= env.max_steps

            dx = env.goal[0] - env.robot.x
            dy = env.goal[1] - env.robot.y
            heading_err = float(
                (np.arctan2(dy, dx) - env.robot.theta + np.pi) % (2.0 * np.pi) - np.pi
            )

            reward, _ = reward_fn.compute(
                prev_dist=prev_dist,
                curr_dist=curr_dist,
                heading_err=heading_err,
                min_lidar_dist=min_d,
                action=exec_action,
                prev_action=prev_action,
                reached=reached,
                collided=collided,
                timeout=timeout,
                step_idx=env.steps,
                max_steps=env.max_steps,
                dwa_override=was_overridden,
            )

            env.prev_dist = curr_dist
            env.prev_action = exec_action.copy()
            done = bool(collided or reached or timeout)
            next_state = _extract_raw_from_reset_or_step(None, env, codec, pts_ego)

            buf_s.append(state)
            buf_a.append(exec_action)
            buf_lp.append(log_prob)
            buf_r.append(reward)
            buf_d.append(done)
            buf_v.append(value)

            curr_ep_ret += reward
            state = next_state

            if done:
                ep_rewards.append(curr_ep_ret)
                ep_success.append(1.0 if reached else 0.0)
                ep_collision.append(1.0 if collided else 0.0)
                ep_timeout.append(1.0 if (timeout and not reached and not collided) else 0.0)
                curr_ep_ret = 0.0
                rst = env.reset()
                state = _extract_raw_from_reset_or_step(rst, env, codec, rst["pts_ego"])

        if len(buf_s) < 8:
            break

        _, _, last_val = agent.act(state, deterministic=True, rng=rng)
        adv, ret = compute_gae(
            np.asarray(buf_r, dtype=np.float32),
            np.asarray(buf_v, dtype=np.float32),
            buf_d,
            last_val,
        )

        agent.update_ppo(
            states=np.asarray(buf_s, dtype=np.float32),
            actions=np.asarray(buf_a, dtype=np.float32),
            old_log_probs=np.asarray(buf_lp, dtype=np.float32),
            returns=ret,
            advantages=adv,
            lr_actor=lr_actor,
            lr_critic=lr_critic,
            rng=rng,
        )
        completed_updates += 1

        avg_r = float(np.mean(ep_rewards[-30:])) if ep_rewards else 0.0
        succ_rate = float(np.mean(ep_success[-30:]) * 100.0) if ep_success else 0.0
        col_rate = float(np.mean(ep_collision[-30:]) * 100.0) if ep_collision else 0.0
        to_rate = float(np.mean(ep_timeout[-30:]) * 100.0) if ep_timeout else 0.0
        ovr_rate = float(upd_overrides / max(upd_steps, 1) * 100.0)
        elapsed = time.perf_counter() - t0

        history.append({
            "update": upd,
            "avg_reward_30ep": avg_r,
            "success_pct": succ_rate,
            "collision_pct": col_rate,
            "timeout_pct": to_rate,
            "override_pct": ovr_rate,
            "elapsed_s": elapsed,
        })

        # Track best checkpoint
        if len(ep_success) >= 5:
            score = succ_rate * 2.0 + avg_r * 0.1 - col_rate
            if score >= best_score:
                best_score = score
                agent.save_checkpoint(save_path)

        if upd % 10 == 0 or upd == 1 or upd == total_updates:
            log_fn(
                f"[Upd {upd:3d}/{total_updates}] "
                f"AvgR(30ep)={avg_r:6.2f} | Success={succ_rate:5.1f}% | "
                f"Collision={col_rate:5.1f}% | Timeout={to_rate:5.1f}% | "
                f"DWA_Ovr={ovr_rate:4.1f}% | Elapsed={elapsed:5.1f}s"
            )

    if best_score < -1e8:
        saved_file = agent.save_checkpoint(save_path)
    else:
        saved_file = save_path if save_path.lower().endswith(".npz") else save_path + ".npz"

    if history_path:
        os.makedirs(os.path.dirname(os.path.abspath(history_path)), exist_ok=True)
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    log_fn(f"✅ Đã lưu trọng số ({completed_updates} updates) vào: {os.path.abspath(saved_file)}")
    return saved_file


class TrainerGUI:
    """Giao diện Tkinter nâng cấp hỗ trợ Pure PPO & Hybrid ANN+DWA."""

    def __init__(self, root):
        self.root = root
        self.root.title("PPO + Hybrid ANN-DWA Trainer - NavEnv")
        self.log_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker_thread = None

        default_file = os.path.abspath(os.path.join("models", "hybrid_ann_dwa_weights.npz"))

        main_frm = ttk.Frame(root, padding=10)
        main_frm.pack(fill="both", expand=True)

        mode_frm = ttk.LabelFrame(main_frm, text="Chế độ huấn luyện", padding=8)
        mode_frm.pack(fill="x", pady=4)

        self.mode_var = tk.StringVar(value="resume")
        ttk.Radiobutton(
            mode_frm, text="Tải file cũ & Train tiếp", variable=self.mode_var,
            value="resume", command=self._sync_mode_ui
        ).grid(row=0, column=0, sticky="w", padx=5)
        ttk.Radiobutton(
            mode_frm, text="Train mới từ đầu", variable=self.mode_var,
            value="fresh", command=self._sync_mode_ui
        ).grid(row=0, column=1, sticky="w", padx=15)

        hybrid_frm = ttk.LabelFrame(main_frm, text="Kiến trúc kết hợp (ANN & DWA)", padding=8)
        hybrid_frm.pack(fill="x", pady=4)
        self.train_mode_var = tk.StringVar(value="warmstart_hybrid")
        ttk.Radiobutton(
            hybrid_frm, text="DWA Warm-Start + Hybrid PPO", variable=self.train_mode_var, value="warmstart_hybrid"
        ).grid(row=0, column=0, sticky="w", padx=5)
        ttk.Radiobutton(
            hybrid_frm, text="Hybrid PPO + DWA Shield", variable=self.train_mode_var, value="hybrid_shield"
        ).grid(row=0, column=1, sticky="w", padx=10)
        ttk.Radiobutton(
            hybrid_frm, text="Pure PPO (ANN thuần)", variable=self.train_mode_var, value="pure_ppo"
        ).grid(row=0, column=2, sticky="w", padx=10)

        rew_frm = ttk.LabelFrame(main_frm, text="Hàm thưởng (Reward)", padding=8)
        rew_frm.pack(fill="x", pady=4)
        self.reward_var = tk.StringVar(value="balanced")
        ttk.Radiobutton(
            rew_frm, text="Cân bằng (reward_fn - Mượt & an toàn)", variable=self.reward_var, value="balanced"
        ).grid(row=0, column=0, sticky="w", padx=5)
        ttk.Radiobutton(
            rew_frm, text="Ưu tiên thời gian tới đích (reward_fn_fast)", variable=self.reward_var, value="fast"
        ).grid(row=0, column=1, sticky="w", padx=15)

        file_frm = ttk.LabelFrame(main_frm, text="File trọng số (.npz)", padding=8)
        file_frm.pack(fill="x", pady=4)

        ttk.Label(file_frm, text="File tải lên:").grid(row=0, column=0, sticky="w")
        self.load_var = tk.StringVar(value=default_file)
        self.load_entry = ttk.Entry(file_frm, textvariable=self.load_var, width=48)
        self.load_entry.grid(row=0, column=1, padx=5, sticky="ew")
        self.browse_btn = ttk.Button(file_frm, text="Chọn file...", command=self._browse_load_file)
        self.browse_btn.grid(row=0, column=2)

        ttk.Label(file_frm, text="File lưu ra:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.save_var = tk.StringVar(value=default_file)
        self.save_entry = ttk.Entry(file_frm, textvariable=self.save_var, width=48)
        self.save_entry.grid(row=1, column=1, padx=5, pady=(6, 0), sticky="ew")
        ttk.Button(file_frm, text="Lưu thành...", command=self._browse_save_file).grid(row=1, column=2, pady=(6, 0))
        file_frm.columnconfigure(1, weight=1)

        cfg_frm = ttk.LabelFrame(main_frm, text="Tham số huấn luyện", padding=8)
        cfg_frm.pack(fill="x", pady=4)

        ttk.Label(cfg_frm, text="Updates:").grid(row=0, column=0, sticky="w")
        self.updates_var = tk.StringVar(value="100")
        ttk.Entry(cfg_frm, textvariable=self.updates_var, width=8).grid(row=0, column=1, padx=4)

        ttk.Label(cfg_frm, text="Steps/Upd:").grid(row=0, column=2, sticky="w", padx=(10, 0))
        self.steps_var = tk.StringVar(value="512")
        ttk.Entry(cfg_frm, textvariable=self.steps_var, width=8).grid(row=0, column=3, padx=4)

        ttk.Label(cfg_frm, text="Boxes tĩnh:").grid(row=0, column=4, sticky="w", padx=(10, 0))
        self.boxes_var = tk.StringVar(value="3")
        ttk.Entry(cfg_frm, textvariable=self.boxes_var, width=6).grid(row=0, column=5, padx=4)

        ttk.Label(cfg_frm, text="Obs động:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.dyn_var = tk.StringVar(value="1")
        ttk.Entry(cfg_frm, textvariable=self.dyn_var, width=8).grid(row=1, column=1, padx=4, pady=(6, 0))

        ttk.Label(cfg_frm, text="LR Actor:").grid(row=1, column=2, sticky="w", padx=(10, 0), pady=(6, 0))
        self.lr_var = tk.StringVar(value="0.00015")
        ttk.Entry(cfg_frm, textvariable=self.lr_var, width=10).grid(row=1, column=3, padx=4, pady=(6, 0))

        self.rand_layout_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(cfg_frm, text="Random layout", variable=self.rand_layout_var).grid(
            row=1, column=4, columnspan=2, sticky="w", padx=(10, 0), pady=(6, 0)
        )

        btn_frm = ttk.Frame(main_frm)
        btn_frm.pack(fill="x", pady=6)

        self.start_btn = ttk.Button(btn_frm, text="Bắt đầu Train", command=self._on_start)
        self.start_btn.pack(side="left", padx=4)

        self.stop_btn = ttk.Button(btn_frm, text="Dừng & Lưu", command=self._on_stop, state="disabled")
        self.stop_btn.pack(side="left", padx=4)

        ttk.Button(btn_frm, text="Xóa log", command=self._on_clear_log).pack(side="right", padx=4)

        log_frm = ttk.LabelFrame(main_frm, text="Nhật ký huấn luyện", padding=6)
        log_frm.pack(fill="both", expand=True)

        self.log_text = tk.Text(log_frm, height=12, width=78, state="disabled", wrap="word")
        self.log_text.pack(fill="both", expand=True)

        self._sync_mode_ui()
        self.root.after(100, self._poll_log_queue)

    def _sync_mode_ui(self):
        is_resume = (self.mode_var.get() == "resume")
        state = "normal" if is_resume else "disabled"
        self.load_entry.config(state=state)
        self.browse_btn.config(state=state)

    def _browse_load_file(self):
        path = filedialog.askopenfilename(
            title="Chọn file trọng số (.npz)",
            filetypes=[("NumPy weights", "*.npz"), ("All files", "*.*")]
        )
        if path:
            self.load_var.set(path)
            self.save_var.set(path)

    def _browse_save_file(self):
        path = filedialog.asksaveasfilename(
            title="Lưu file trọng số (.npz)",
            defaultextension=".npz",
            filetypes=[("NumPy weights", "*.npz"), ("All files", "*.*")]
        )
        if path:
            self.save_var.set(path)

    def _enqueue_log(self, msg):
        self.log_queue.put(str(msg))

    def _poll_log_queue(self):
        while not self.log_queue.empty():
            msg = self.log_queue.get_nowait()
            self.log_text.config(state="normal")
            self.log_text.insert("end", msg + "\n")
            self.log_text.see("end")
            self.log_text.config(state="disabled")

        if self.worker_thread is not None and not self.worker_thread.is_alive():
            self.worker_thread = None
            self.start_btn.config(state="normal")
            self.stop_btn.config(state="disabled")

        self.root.after(100, self._poll_log_queue)

    def _on_clear_log(self):
        self.log_text.config(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.config(state="disabled")

    def _on_start(self):
        if self.worker_thread is not None and self.worker_thread.is_alive():
            return

        try:
            total_updates = int(self.updates_var.get().strip())
            steps_per_update = int(self.steps_var.get().strip())
            num_boxes = int(self.boxes_var.get().strip())
            num_dyn = int(self.dyn_var.get().strip())
            lr_actor = float(self.lr_var.get().strip())
        except ValueError:
            messagebox.showerror("Lỗi nhập liệu", "Vui lòng nhập đúng định dạng số cho các tham số.")
            return

        save_path = self.save_var.get().strip()
        if not save_path:
            messagebox.showerror("Thiếu tên file", "Vui lòng nhập tên file lưu trọng số.")
            return

        load_path = None
        if self.mode_var.get() == "resume":
            load_path = self.load_var.get().strip()
            if not load_path:
                messagebox.showerror("Thiếu tên file", "Vui lòng nhập tên file cũ cần tải lên để train tiếp.")
                return
            if not os.path.exists(load_path) and not os.path.exists(load_path + ".npz"):
                messagebox.showerror("Không tìm thấy file", f"Không tìm thấy file: {load_path}")
                return

        self.stop_event.clear()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")

        def _runner():
            try:
                train_loop(
                    total_updates=total_updates,
                    steps_per_update=steps_per_update,
                    save_path=save_path,
                    load_path=load_path,
                    train_mode=self.train_mode_var.get(),
                    reward_mode=self.reward_var.get(),
                    num_random_boxes=num_boxes,
                    num_dynamic_obs=num_dyn,
                    randomize_layout=self.rand_layout_var.get(),
                    lr_actor=lr_actor,
                    lr_critic=lr_actor * 4.0,
                    log_fn=self._enqueue_log,
                    stop_event=self.stop_event,
                )
            except Exception as exc:
                self._enqueue_log(f"❌ Lỗi huấn luyện: {exc}")

        self.worker_thread = threading.Thread(target=_runner, daemon=True)
        self.worker_thread.start()

    def _on_stop(self):
        self.stop_event.set()
        self._enqueue_log("⏳ Đang dừng và lưu trọng số hiện tại...")

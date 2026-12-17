"""Unit & integration tests for DRL + Hybrid ANN+DWA modules."""
import numpy as np
import pytest

from src.teacher_base.Robot import Differential_Robot
from src.drl.state_action import StateActionCodec
from src.drl.reward_fn import NavigationReward, FastNavigationReward
from src.drl.nav_env import NavEnv
from src.drl.train_ppo import ActorCriticNumPy, TrainerGUI
from src.planning.ann_planner import ANN_Planner
from src.planning.dwa_planner import EnhancedDWAPlanner
from src.planning.hybrid_ann_dwa_planner import HybridANNDWAPlanner
from src.integration.simulator import AutonomousRobotSimulator


def test_state_action_codec_roundtrip():
    codec = StateActionCodec(num_lidar_sectors=24, v_min=0.0, v_max=1.5, omega_max=1.5)
    assert codec.state_dim == 31
    pts_ego = np.array([[3.0, 0.0], [0.0, 4.0], [-5.0, 1.0]])
    s = codec.encode_state(
        {"pts_ego": pts_ego, "dist_goal": 10.0, "heading_err": 0.5, "v": 0.75, "omega": 0.3},
        prev_action=np.array([0.2, -0.1]),
    )
    assert s.shape == (31,)
    assert np.all(np.isfinite(s))

    a = np.array([0.4, -0.6], dtype=np.float32)
    v_cmd, w_cmd, vl, vr = codec.decode_action(a, wheel_base_L=1.0)
    a_rt = codec.encode_action(v_cmd, w_cmd)
    assert np.allclose(a, a_rt, atol=1e-5)
    assert (vr - vl) == pytest.approx(w_cmd, abs=1e-5)


def test_rewards_and_override_penalty():
    bal = NavigationReward(k_override=0.35)
    r_clean, _ = bal.compute(5.0, 4.5, 0.0, 5.0, [0.5, 0.0], [0.5, 0.0], False, False, False, dwa_override=False)
    r_ovr, bd = bal.compute(5.0, 4.5, 0.0, 5.0, [0.5, 0.0], [0.5, 0.0], False, False, False, dwa_override=True)
    assert r_ovr < r_clean
    assert bd["r_override"] == pytest.approx(-0.35)

    fast = FastNavigationReward()
    r_fast, _ = fast.compute(5.0, 4.5, 0.0, 5.0, [0.5, 0.0], [0.5, 0.0], True, False, False, step_idx=10, max_steps=100)
    assert r_fast > 60.0


def test_nav_env_reset_and_step():
    env = NavEnv(num_random_boxes=2, num_dynamic_obs=1, randomize_layout=True, seed=7)
    obs = env.reset()
    assert "pts_ego" in obs
    assert obs["dist_goal"] >= 5.0
    env.robot.v_l = 1.0
    env.robot.v_r = 1.0
    env.robot.update_pose(0.1)
    for d in env.dynamic_obs:
        d.step(0.1)
    pts_ego = env._world_to_ego(np.array([[10.0, 0.0]]))
    collided, min_d = env._check_collision(pts_ego)
    assert isinstance(collided, bool)
    assert min_d > 0.0


def test_actor_critic_save_load_and_hybrid_shield(tmp_path):
    agent = ActorCriticNumPy(state_dim=31, action_dim=2, hidden_dim=128, seed=1)
    ckpt = tmp_path / "test_weights.npz"
    agent.save_checkpoint(str(ckpt))

    agent2 = ActorCriticNumPy(state_dim=31, action_dim=2, hidden_dim=128, seed=2)
    agent2.load_checkpoint(str(ckpt))
    assert np.allclose(agent.w1, agent2.w1)

    robot = Differential_Robot(L=1.0, robot_length=2.0, robot_width=1.0, wheel_length=0.5, wheel_width=0.5)
    ann = ANN_Planner(robot, weights_path=str(ckpt), max_speed=1.5, omega_max=1.5)
    dwa = EnhancedDWAPlanner(robot, dt=0.1, predict_time=1.8, safety_margin=0.4)
    hybrid = HybridANNDWAPlanner(ann, dwa)

    # Clear space -> fast path (no override)
    vl, vr, traj, is_safe, ovr = hybrid.plan_with_lidar_detailed(
        goal=(10.0, 0.0), pose=(0.0, 0.0, 0.0), lidar_points_world=np.array([[10.0, 10.0]])
    )
    assert is_safe is True
    assert traj is not None

    # Obstacle right in front of robot -> DWA safety shield must override or stop safely
    front_wall = np.column_stack((np.full(15, 1.3), np.linspace(-1.0, 1.0, 15)))
    vl2, vr2, _, _, ovr2 = hybrid.plan_with_lidar_detailed(
        goal=(10.0, 0.0), pose=(0.0, 0.0, 0.0), lidar_points_world=front_wall
    )
    assert ovr2 is True


def test_simulator_hybrid_mode_runs():
    sim = AutonomousRobotSimulator(scenario="single_static", slam_mode="slam", local_planner="hybrid")
    sim.set_goal((9.0, 0.0))
    for _ in range(25):
        tel = sim.step()
    assert tel.step_count == 25
    assert sim.local_planner_mode == "hybrid"


def test_trainer_gui_smoke():
    import tkinter as tk
    try:
        root = tk.Tk()
    except tk.TclError as e:
        pytest.skip(f"Tk display not available: {e}")
    root.withdraw()
    gui = TrainerGUI(root)
    assert gui.train_mode_var.get() == "warmstart_hybrid"
    root.update_idletasks()
    root.destroy()

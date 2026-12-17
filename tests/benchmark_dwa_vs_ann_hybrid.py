"""
Benchmark comparing DWA vs ANN vs Hybrid (ANN + DWA) across:
1. The 5 teacher benchmark goals from Updated_Files_for_DRL/benchmark_dwa_vs_ann.py
2. Challenging integrated simulator scenarios (multi_obstacles, dynamic_obstacle)
Saves real measured metrics to results/benchmark_hybrid_results.json.
"""
import json
import math
import time
from pathlib import Path
import numpy as np
import matplotlib.patches as patches

from src.teacher_base.Robot import Differential_Robot
from src.teacher_base.Obstacle import Obstacle
from src.teacher_base.lidar import simulate_lidar
from src.mapping.occupancy_grid import EnhancedOccupancyGridMap
from src.planning.dwa_planner import EnhancedDWAPlanner
from src.planning.ann_planner import ANN_Planner
from src.planning.hybrid_ann_dwa_planner import HybridANNDWAPlanner
from src.control.collision import check_full_body_collision
from src.integration.simulator import AutonomousRobotSimulator


def build_teacher_scene():
    dt = 0.1
    L = 1.0
    robot = Differential_Robot(L, robot_length=2.0, robot_width=1.0, wheel_length=0.5, wheel_width=0.5)
    static_obs = Obstacle()
    static_obs.add(patches.Rectangle((-6.0, -5.0), 3.2, 3.2, color="gray"))
    static_obs.add(patches.Circle((10.0, 11.0), 2.0, color="gray"))
    static_obs.add(patches.Rectangle((5.0, -10.0), 6.0, 2.3, color="dimgray"))

    walls = [
        patches.Rectangle((-20.0, -20.0), 1.0, 35.0, color="black"),
        patches.Rectangle((19.0, -20.0), 1.0, 40.0, color="black"),
        patches.Rectangle((-20.0, -20.0), 40.0, 1.0, color="black"),
        patches.Rectangle((-20.0, 19.0), 40.0, 1.0, color="black"),
    ]
    lidar_obs = list(static_obs.obs) + walls

    grid_map = EnhancedOccupancyGridMap(-20.0, 20.0, -20.0, 20.0, resolution=0.1)
    pts0 = simulate_lidar(0.0, 0.0, 0.0, lidar_obs, max_range=12.0, num_beams=180, noise_std=0.0)
    if len(pts0) > 0:
        grid_map.update(0.0, 0.0, pts0, None)
    return dt, robot, lidar_obs, grid_map


def run_teacher_episode(planner_type, goal, weights_path="models/hybrid_ann_dwa_weights.npz", max_steps=350, goal_tol=0.5):
    dt, robot, lidar_obs, grid_map = build_teacher_scene()
    dwa = EnhancedDWAPlanner(robot, dt=dt, predict_time=2.0, grid_map=grid_map, safety_margin=0.4)
    dwa.max_speed = 1.5

    ann = ANN_Planner(
        robot,
        weights_path=weights_path,
        dt=dt,
        grid_map=grid_map,
        lidar_func=simulate_lidar,
        lidar_obstacles=lidar_obs,
        lidar_max_range=12.0,
        lidar_num_beams=180,
        safety_margin=0.4,
        max_speed=1.5,
        omega_max=1.5,
        enable_safety_guard=True,
    )
    hybrid = HybridANNDWAPlanner(ann, dwa, k_ann_dev=0.4)

    exec_times_ms = []
    path_len = 0.0
    prev_xy = (robot.x, robot.y)
    prev_w = 0.0
    dw_list = []
    reached = False
    collided = False

    for _ in range(max_steps):
        if math.hypot(goal[0] - robot.x, goal[1] - robot.y) <= goal_tol:
            reached = True
            break

        pts_w = simulate_lidar(robot.x, robot.y, robot.theta, lidar_obs, max_range=12.0, num_beams=180, noise_std=0.0)
        if len(pts_w) > 0:
            grid_map.update(robot.x, robot.y, pts_w, None)

        t0 = time.perf_counter()
        if planner_type == "DWA":
            v_l, v_r, _, _ = dwa.plan_with_lidar(goal, pose=(robot.x, robot.y, robot.theta), lidar_points_world=pts_w)
        elif planner_type == "ANN":
            v_l, v_r, _, _ = ann.plan_with_lidar(goal, pose=(robot.x, robot.y, robot.theta), lidar_points_world=pts_w)
        elif planner_type == "HYBRID":
            v_l, v_r, _, _ = hybrid.plan_with_lidar(goal, pose=(robot.x, robot.y, robot.theta), lidar_points_world=pts_w)
        else:
            raise ValueError(planner_type)
        exec_times_ms.append((time.perf_counter() - t0) * 1000.0)

        robot.v_l = float(v_l)
        robot.v_r = float(v_r)
        robot.update_pose(dt)

        dw_list.append(abs(robot.omega - prev_w))
        prev_w = robot.omega
        path_len += math.hypot(robot.x - prev_xy[0], robot.y - prev_xy[1])
        prev_xy = (robot.x, robot.y)

        if check_full_body_collision(robot, lidar_obs, pose=(robot.x, robot.y, robot.theta)):
            collided = True
            break

    return {
        "reached": reached,
        "collided": collided,
        "steps": len(exec_times_ms),
        "time_to_goal_s": len(exec_times_ms) * dt,
        "path_len": path_len,
        "mean_ms": float(np.mean(exec_times_ms)) if exec_times_ms else 0.0,
        "max_ms": float(np.max(exec_times_ms)) if exec_times_ms else 0.0,
        "mean_dw": float(np.mean(dw_list)) if dw_list else 0.0,
        "override_pct": hybrid.override_rate * 100.0 if planner_type == "HYBRID" else 0.0,
    }


def run_integrated_comparison(weights_path="models/hybrid_ann_dwa_weights.npz"):
    scenarios = [
        {"name": "multi_obstacles", "goal": (12.0, 0.0), "max_steps": 650, "seed": 3},
        {"name": "dynamic_obstacle", "goal": (10.0, 0.0), "max_steps": 400, "seed": 5},
    ]
    out = []
    for sc in scenarios:
        for p in ("dwa", "ann", "hybrid"):
            np.random.seed(sc["seed"])
            sim = AutonomousRobotSimulator(
                scenario=sc["name"],
                slam_mode="slam",
                local_planner=p,
                weights_path=weights_path,
            )
            sim.set_goal(sc["goal"])
            for _ in range(sc["max_steps"]):
                tel = sim.step()
                if tel.goal_reached:
                    break
            m = sim.get_summary_metrics()
            out.append({
                "scenario": sc["name"],
                "planner": p.upper(),
                "goal_reached": m["goal_reached"],
                "steps": m["steps"],
                "collision_count": m["collision_count"],
                "path_length_m": m["path_length_m"],
                "ekf_rmse_m": m["ekf_icp"]["position_rmse"],
                "override_pct": sim.hybrid.override_rate * 100.0 if p == "hybrid" else 0.0,
            })
    return out


def main():
    goals = [
        (12.0, 5.0),
        (-12.0, 10.0),
        (14.0, -4.0),
        (0.0, 14.0),
        (-10.0, -12.0),
    ]
    weights = "models/hybrid_ann_dwa_weights.npz"
    summary = {"teacher_5goals": {}, "integrated_scenarios": []}

    print("=== 5-Goal Benchmark (DWA vs ANN vs HYBRID) ===")
    for p_name in ("DWA", "ANN", "HYBRID"):
        results = [run_teacher_episode(p_name, g, weights_path=weights) for g in goals]
        succ = float(np.mean([r["reached"] for r in results]) * 100.0)
        col = float(np.mean([r["collided"] for r in results]) * 100.0)
        mean_ms = float(np.mean([r["mean_ms"] for r in results]))
        max_ms = float(np.max([r["max_ms"] for r in results]))
        mean_len = float(np.mean([r["path_len"] for r in results]))
        mean_dw = float(np.mean([r["mean_dw"] for r in results]))
        mean_t = float(np.mean([r["time_to_goal_s"] for r in results]))
        ovr = float(np.mean([r["override_pct"] for r in results]))
        summary["teacher_5goals"][p_name] = {
            "success_pct": succ,
            "collision_pct": col,
            "time_to_goal_s": mean_t,
            "plan_avg_ms": mean_ms,
            "plan_max_ms": max_ms,
            "path_len_m": mean_len,
            "mean_d_omega": mean_dw,
            "override_pct": ovr,
            "episodes": results,
        }
        print(
            f"[{p_name:6s}] Success={succ:5.1f}% | Collision={col:5.1f}% | "
            f"TimeToGoal={mean_t:5.2f}s | PlanTime(avg/max)={mean_ms:4.2f}/{max_ms:4.2f} ms | "
            f"PathLen={mean_len:5.2f}m | |d_omega|={mean_dw:.3f} | Ovr={ovr:4.1f}%"
        )

    print("\n=== Integrated SLAM + A* Scenarios ===")
    integrated = run_integrated_comparison(weights_path=weights)
    summary["integrated_scenarios"] = integrated
    for row in integrated:
        print(
            f"[{row['scenario']:16s} | {row['planner']:6s}] "
            f"reached={row['goal_reached']} steps={row['steps']} "
            f"coll={row['collision_count']} len={row['path_length_m']:.2f}m "
            f"ekf_rmse={row['ekf_rmse_m']:.3f}m ovr={row['override_pct']:.1f}%"
        )

    out_path = Path(__file__).resolve().parents[1] / "results" / "benchmark_hybrid_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved hybrid benchmarks to {out_path}")


if __name__ == "__main__":
    main()

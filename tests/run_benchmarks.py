"""
Benchmark runner for all 10 required scenarios.
Outputs real measured metrics to results/benchmark_results.json.
"""
import json
from pathlib import Path
import numpy as np

from src.integration.simulator import AutonomousRobotSimulator, load_config


SCENARIOS = [
    {"id": 1, "name": "1_empty", "scenario": "empty", "mode": "slam", "goal": (8.0, 0.0), "max_steps": 250, "seed": 1},
    {"id": 2, "name": "2_single_static", "scenario": "single_static", "mode": "slam", "goal": (9.0, 0.0), "max_steps": 350, "seed": 2},
    {"id": 3, "name": "3_multi_obstacles", "scenario": "multi_obstacles", "mode": "slam", "goal": (12.0, 0.0), "max_steps": 650, "seed": 3},
    {"id": 4, "name": "4_narrow_passage", "scenario": "narrow_passage", "mode": "slam", "goal": (11.0, 0.0), "max_steps": 400, "seed": 4},
    {"id": 5, "name": "5_dynamic_obstacle", "scenario": "dynamic_obstacle", "mode": "slam", "goal": (10.0, 0.0), "max_steps": 400, "seed": 5},
    {"id": 6, "name": "6_noisy_lidar", "scenario": "teacher_default", "mode": "slam", "goal": (7.0, 5.0), "max_steps": 400, "seed": 6, "lidar_noise": 0.10},
    {"id": 7, "name": "7_noisy_odometry", "scenario": "teacher_default", "mode": "slam", "goal": (7.0, 5.0), "max_steps": 400, "seed": 7, "slip_std": 0.12},
    {"id": 8, "name": "8_no_path", "scenario": "no_path", "mode": "slam", "goal": (12.0, 12.0), "max_steps": 80, "seed": 8},
    {"id": 9, "name": "9_stuck_recovery", "scenario": "no_path", "mode": "mapping_gt", "goal": (2.6, 0.0), "max_steps": 80, "seed": 9},
    {"id": 10, "name": "10_goal_reached_e2e", "scenario": "teacher_default", "mode": "slam", "goal": (8.0, -4.0), "max_steps": 400, "seed": 10},
]


def run_all_benchmarks():
    cfg_base = load_config()
    results = []
    for item in SCENARIOS:
        np.random.seed(item["seed"])
        cfg = json.loads(json.dumps(cfg_base))
        if "lidar_noise" in item:
            cfg["lidar"]["noise_std"] = item["lidar_noise"]
        if "slip_std" in item:
            cfg["localization"]["odometry"]["slip_std"] = item["slip_std"]

        sim = AutonomousRobotSimulator(config=cfg, scenario=item["scenario"], slam_mode=item["mode"])
        sim.set_goal(item["goal"])
        for _ in range(item["max_steps"]):
            tel = sim.step()
            if tel.goal_reached:
                break
        m = sim.get_summary_metrics()
        m["benchmark_id"] = item["id"]
        m["benchmark_name"] = item["name"]
        m["goal"] = list(item["goal"])
        results.append(m)
        print(
            f"[{item['name']}] reached={m['goal_reached']} status={m['nav_status']} "
            f"coll={m['collision_count']} steps={m['steps']} "
            f"ekf_rmse={m['ekf_icp']['position_rmse']:.3f}m "
            f"odom_rmse={m['odom_only']['position_rmse']:.3f}m "
            f"fps={m['sim_fps']:.1f}"
        )

    out_path = Path(__file__).resolve().parents[1] / "results" / "benchmark_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved benchmarks to {out_path}")


if __name__ == "__main__":
    run_all_benchmarks()

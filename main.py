"""
Main entry point for Autonomous Mobile Robot Simulation.
Supports GUI mode (default) and headless simulation/benchmark mode (--headless).
"""
import argparse
import json
import tkinter as tk

from src.integration.simulator import AutonomousRobotSimulator, load_config
from src.gui.simulator_gui import UnifiedRobotGUI


def parse_args():
    parser = argparse.ArgumentParser(description="Autonomous Mobile Robot Simulation (MVP 1+2+3)")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument(
        "--scenario",
        type=str,
        default="teacher_default",
        choices=[
            "empty",
            "teacher_default",
            "single_static",
            "multi_obstacles",
            "narrow_passage",
            "dynamic_obstacle",
            "no_path",
        ],
        help="Initial simulation scenario",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="slam",
        choices=["slam", "mapping_gt", "localization", "odom_only"],
        help="Localization/Mapping mode",
    )
    parser.add_argument(
        "--planner",
        type=str,
        default=None,
        choices=["dwa", "ann", "hybrid"],
        help="Local planner mode (dwa, ann, or hybrid)",
    )
    parser.add_argument("--weights", type=str, default=None, help="Path to ANN/Hybrid .npz weights")
    parser.add_argument("--headless", action="store_true", help="Run headless smoke simulation")
    parser.add_argument("--goal", type=float, nargs=2, default=None, help="Goal X Y for headless mode")
    parser.add_argument("--steps", type=int, default=300, help="Max steps for headless mode")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    sim = AutonomousRobotSimulator(
        config=cfg,
        scenario=args.scenario,
        slam_mode=args.mode,
        local_planner=args.planner,
        weights_path=args.weights,
    )

    if args.headless:
        if args.goal is not None:
            sim.set_goal((args.goal[0], args.goal[1]))
        else:
            sim.set_goal((8.0, 4.0))
        for _ in range(args.steps):
            tel = sim.step()
            if tel.goal_reached:
                break
        print(json.dumps(sim.get_summary_metrics(), indent=2))
        return

    root = tk.Tk()
    UnifiedRobotGUI(root, sim)
    root.mainloop()


if __name__ == "__main__":
    main()

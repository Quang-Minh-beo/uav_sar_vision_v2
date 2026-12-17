"""
Entry point for training Pure PPO or Hybrid ANN+DWA models.
Run with --gui for Tkinter TrainerGUI, or headless CLI by default.
"""
import argparse
import tkinter as tk

from src.drl.train_ppo import TrainerGUI, train_loop


def parse_args():
    parser = argparse.ArgumentParser(description="Hybrid ANN + DWA PPO Trainer")
    parser.add_argument("--gui", action="store_true", help="Launch TrainerGUI")
    parser.add_argument(
        "--mode",
        type=str,
        default="warmstart_hybrid",
        choices=["pure_ppo", "hybrid_shield", "warmstart_hybrid"],
        help="Training architecture mode",
    )
    parser.add_argument(
        "--reward",
        type=str,
        default="balanced",
        choices=["balanced", "fast"],
        help="Reward function mode",
    )
    parser.add_argument("--updates", type=int, default=60, help="Total PPO updates")
    parser.add_argument("--steps-per-update", type=int, default=512, help="Rollout steps per update")
    parser.add_argument("--warmstart-samples", type=int, default=2000, help="DWA imitation samples")
    parser.add_argument("--boxes", type=int, default=3, help="Number of random static boxes")
    parser.add_argument("--dyn-obs", type=int, default=1, help="Number of dynamic obstacles")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Actor learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save", type=str, default="models/hybrid_ann_dwa_weights.npz", help="Output .npz path")
    parser.add_argument("--load", type=str, default=None, help="Existing .npz weights to resume from")
    parser.add_argument("--no-random-layout", action="store_true", help="Use fixed teacher_default layout")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.gui:
        root = tk.Tk()
        TrainerGUI(root)
        root.mainloop()
        return

    train_loop(
        total_updates=args.updates,
        steps_per_update=args.steps_per_update,
        save_path=args.save,
        load_path=args.load,
        train_mode=args.mode,
        reward_mode=args.reward,
        warmstart_samples=args.warmstart_samples,
        num_random_boxes=args.boxes,
        num_dynamic_obs=args.dyn_obs,
        randomize_layout=not args.no_random_layout,
        lr_actor=args.lr,
        lr_critic=args.lr * 4.0,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

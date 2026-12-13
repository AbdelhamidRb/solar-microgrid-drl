"""Train the DQN and save its learning curve and episode history."""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def print_progress(entry):
    if entry["episode"] % 100 == 0:
        reward = entry["eval_reward"]
        validation = f"{reward:.2f}" if reward is not None else "-"
        print(
            f"{entry['episode']:7d}  {entry['epsilon']:7.3f}  "
            f"{entry['train_reward']:15.2f}  {validation:>17}",
            flush=True,
        )


def save_training_curve(history, evaluations, path):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    axis.plot(
        [entry["episode"] for entry in history],
        [entry["train_reward"] for entry in history],
        label="Training (last 100 episodes)",
    )
    axis.plot(
        [entry["episode"] for entry in evaluations],
        [entry["eval_reward"] for entry in evaluations],
        marker="o",
        markersize=3,
        label="Validation (30 days)",
    )
    axis.set(xlabel="Episode", ylabel="Mean reward")
    axis.legend()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=2000, help="Number of training episodes")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    import torch

    from src.train import train_agent

    # The small CPU network does not benefit from a large thread pool.
    torch.set_num_threads(1)
    print("Episode  Epsilon  Training reward  Validation reward", flush=True)
    start = perf_counter()
    history = train_agent(episodes=args.episodes, progress_callback=print_progress)
    elapsed = perf_counter() - start

    results = Path("results")
    with (results / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["episode", "epsilon", "train_reward", "eval_reward"])
        writer.writeheader()
        writer.writerows(history)

    evaluations = [entry for entry in history if entry["eval_reward"] is not None]
    # Keep the plotting libraries and PyTorch in separate processes on Windows.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as executor:
        plot = executor.submit(save_training_curve, history, evaluations, results / "training_curve.png")
        plot.result()

    best = max(evaluations, key=lambda entry: entry["eval_reward"])
    print(f"Best validation reward: {best['eval_reward']:.2f} (episode {best['episode']})")
    print(f"Total training time: {elapsed:.2f} s")


if __name__ == "__main__":
    main()

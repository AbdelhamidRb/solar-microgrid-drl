"""Compare baseline policies over the same 30 seeded days."""

import sys
from pathlib import Path
from statistics import mean


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline import idle_action, make_random_policy, rule_based_action, run_episode
from src.environment import MicrogridEnv


def main():
    env = MicrogridEnv()
    policies = {
        "Rule-based": rule_based_action,
        "Idle": idle_action,
        "Random": make_random_policy(seed=0),
    }
    columns = (
        ("Reward", "total_reward"),
        ("Grid cost (DH)", "grid_cost_dh"),
        ("Grid import (kWh)", "grid_import_kwh"),
        ("Unmet demand (kWh)", "unmet_kwh"),
        ("Battery use (kWh)", "battery_use_kwh"),
    )

    print("Daily averages over 30 days (environment seeds 0-29)")
    print(f"{'Policy':<12}  " + "  ".join(f"{label:>18}" for label, _ in columns))
    for name, policy in policies.items():
        episodes = [run_episode(env, policy, seed) for seed in range(30)]
        averages = [mean(episode[key] for episode in episodes) for _, key in columns]
        print(f"{name:<12}  " + "  ".join(f"{value:18.2f}" for value in averages))

    env.close()


if __name__ == "__main__":
    main()

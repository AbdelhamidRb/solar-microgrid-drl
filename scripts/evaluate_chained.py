"""Compare policies over ten weeks of seven consecutive days."""

import csv
import sys
from pathlib import Path


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import evaluate_chained_policies


def main():
    results = evaluate_chained_policies()
    columns = (
        ("reward_mean", "Reward mean", ".2f"),
        ("reward_std", "Reward std", ".2f"),
        ("grid_cost_dh", "Grid cost (DH)", ".2f"),
        ("grid_import_kwh", "Grid import (kWh)", ".2f"),
        ("unmet_kwh", "Unmet (kWh)", ".2f"),
        ("battery_use_kwh", "Battery use (kWh)", ".2f"),
        ("final_soc", "Week-end SoC", ".2%"),
    )

    print("Daily averages over 10 weeks of 7 chained days (seeds 0-69)")
    print(f"{'Policy':<10}  " + "  ".join(label for _, label, _ in columns))
    for name, metrics in results.items():
        values = "  ".join(
            f"{format(metrics[key], spec):>{len(label)}}" for key, label, spec in columns
        )
        print(f"{name:<10}  {values}")

    output = Path("results/evaluation_chained.csv")
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["policy", *(key for key, _, _ in columns)])
        writer.writeheader()
        writer.writerows({"policy": name, **metrics} for name, metrics in results.items())
    print(f"Saved results to {output.as_posix()}")


if __name__ == "__main__":
    main()

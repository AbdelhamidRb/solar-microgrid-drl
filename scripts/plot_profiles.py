"""Save a plot of the three simulated daily profiles."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.profiles import demand_profile, price_profile, solar_profile


def main():
    hours = np.arange(24)
    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout="constrained")

    axes[0].plot(hours, solar_profile(), color="tab:orange")
    axes[0].set_ylabel("Solar power (kW)")
    axes[1].plot(hours, demand_profile(), color="tab:blue")
    axes[1].set_ylabel("Demand (kW)")
    axes[2].step(hours, price_profile(), where="post", color="tab:green")
    axes[2].set_ylabel("Price (DH/kWh)")
    axes[2].set_xlabel("Hour of day")
    axes[2].set_xticks(hours)

    output = PROJECT_ROOT / "results" / "profiles.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)
    print(f"Saved plot to {output}")


if __name__ == "__main__":
    main()

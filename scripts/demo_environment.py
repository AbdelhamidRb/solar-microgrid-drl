"""Run one reproducible day of random microgrid actions."""

import sys
from pathlib import Path


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.environment import MicrogridEnv


def main():
    seed = 42
    env = MicrogridEnv()
    env.reset(seed=seed)
    env.action_space.seed(seed)
    action_names = ("Idle", "Charge", "Discharge")
    totals = dict.fromkeys(
        ("solar_kw", "demand_kw", "grid_import_kwh", "unmet_kwh", "cost_dh", "battery_use_kwh"),
        0.0,
    )
    total_reward = 0.0

    print(f"Random microgrid day (seed {seed})")
    print(
        "Hour  Solar kW  Demand kW  DH/kWh     Action  Battery %  Grid kWh  Unmet kWh   Reward"
    )
    terminated = truncated = False
    while not (terminated or truncated):
        action = env.action_space.sample()
        _, reward, terminated, truncated, info = env.step(action)
        print(
            f"{info['hour']:02d}     {info['solar_kw']:6.2f}     {info['demand_kw']:6.2f}"
            f"  {info['price']:6.2f}  {action_names[action]:>9}  {info['soc']:9.2%}"
            f"  {info['grid_import_kwh']:8.2f}  {info['unmet_kwh']:9.2f}  {reward:7.2f}"
        )
        for key in totals:
            totals[key] += info[key]
        total_reward += reward

    print("\nDaily totals")
    print(f"Solar generation: {totals['solar_kw']:.2f} kWh")
    print(f"Electricity demand: {totals['demand_kw']:.2f} kWh")
    print(f"Grid import: {totals['grid_import_kwh']:.2f} kWh")
    print(f"Unmet demand: {totals['unmet_kwh']:.2f} kWh")
    print(f"Grid cost: {totals['cost_dh']:.2f} DH")
    print(f"Battery use: {totals['battery_use_kwh']:.2f} kWh")
    print(f"Final battery level: {info['soc']:.2%}")
    print(f"Total reward: {total_reward:.2f}")
    env.close()


if __name__ == "__main__":
    main()

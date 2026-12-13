"""Baseline policies and episode metrics for the solar microgrid."""

import numpy as np


def rule_based_action(observation):
    """Charge on solar surplus and discharge on expensive demand."""
    _, soc, solar, demand, price = observation
    solar_kw = solar * 5
    demand_kw = demand * 3
    price_dh = price * 2

    if solar_kw > demand_kw and soc < 0.99:
        return 1
    if demand_kw > solar_kw and soc > 0.05 and price_dh >= 1.1:
        return 2
    return 0


def idle_action(observation):
    """Leave the battery idle."""
    return 0


def make_random_policy(seed):
    """Return a policy with its own seeded random number generator."""
    rng = np.random.default_rng(seed)

    def random_action(observation):
        return int(rng.integers(3))

    return random_action


def run_episode(env, policy, seed):
    """Play one seeded day and return reward, energy, and cost metrics."""
    observation, _ = env.reset(seed=seed)
    metrics = {
        "total_reward": 0.0,
        "grid_cost_dh": 0.0,
        "grid_import_kwh": 0.0,
        "unmet_kwh": 0.0,
        "battery_use_kwh": 0.0,
    }

    terminated = truncated = False
    while not (terminated or truncated):
        action = policy(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        metrics["total_reward"] += reward
        metrics["grid_cost_dh"] += info["cost_dh"]
        metrics["grid_import_kwh"] += info["grid_import_kwh"]
        metrics["unmet_kwh"] += info["unmet_kwh"]
        metrics["battery_use_kwh"] += info["battery_use_kwh"]

    metrics["final_soc"] = info["soc"]
    return metrics

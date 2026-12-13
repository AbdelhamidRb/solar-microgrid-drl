"""Collect hourly traces and action frequencies for microgrid policies."""

from collections import Counter

from .environment import MicrogridEnv


def collect_trace(policy, seed):
    """Return hourly data for one day, including the SoC after each action."""
    info_keys = ("hour", "solar_kw", "demand_kw", "price", "soc", "grid_import_kwh", "unmet_kwh")
    trace = {key: [] for key in (*info_keys, "action", "reward")}
    env = MicrogridEnv()
    try:
        observation, _ = env.reset(seed=seed)
        terminated = truncated = False
        while not (terminated or truncated):
            action = policy(observation)
            observation, reward, terminated, truncated, info = env.step(action)
            for key in info_keys:
                trace[key].append(info[key])
            trace["action"].append(action)
            trace["reward"].append(reward)
    finally:
        env.close()
    return trace


def action_distribution(policy, seeds):
    """Return the percentage of hours assigned to each action."""
    counts = Counter()
    for seed in seeds:
        counts.update(collect_trace(policy, seed)["action"])

    total = sum(counts.values())
    if total == 0:
        raise ValueError("At least one day seed is required.")
    return {
        name: 100 * counts[action] / total
        for action, name in enumerate(("idle", "charge", "discharge"))
    }

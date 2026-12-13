"""Evaluate the trained DQN and baseline policies on the same days."""

from statistics import mean, pstdev

from .baseline import idle_action, make_random_policy, rule_based_action, run_episode
from .dqn import DQNAgent
from .environment import MicrogridEnv


def _load_policies(model_path):
    agent = DQNAgent()
    agent.load(model_path)

    def greedy_policy(observation):
        return agent.act(observation, epsilon=0.0)

    return {
        "DQN": greedy_policy,
        "Rule-based": rule_based_action,
        "Idle": idle_action,
        "Random": make_random_policy(seed=0),
    }


def _summarize_days(days, final_socs):
    rewards = [day["total_reward"] for day in days]
    return {
        "reward_mean": mean(rewards),
        "reward_std": pstdev(rewards),
        "grid_cost_dh": mean(day["grid_cost_dh"] for day in days),
        "grid_import_kwh": mean(day["grid_import_kwh"] for day in days),
        "unmet_kwh": mean(day["unmet_kwh"] for day in days),
        "battery_use_kwh": mean(day["battery_use_kwh"] for day in days),
        "final_soc": mean(final_socs),
    }


def evaluate_policies(seeds=range(30), model_path="results/dqn_model.pt"):
    """Return daily means and population reward standard deviations by policy."""
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("At least one evaluation seed is required.")

    policies = _load_policies(model_path)
    env = MicrogridEnv()
    results = {}
    try:
        for name, policy in policies.items():
            days = [run_episode(env, policy, seed) for seed in seeds]
            results[name] = _summarize_days(days, (day["final_soc"] for day in days))
    finally:
        env.close()
    return results


def _play_chained_days(policy, day_seeds, initial_soc):
    env = MicrogridEnv(initial_soc=initial_soc)
    try:
        for seed in day_seeds:
            day = run_episode(env, policy, seed)
            env.initial_soc = day["final_soc"]
            yield day
    finally:
        env.close()


def run_chained_days(policy, day_seeds, initial_soc=0.5):
    """Run consecutive days and return cumulative metrics and the last SoC."""
    days = list(_play_chained_days(policy, day_seeds, initial_soc))
    if not days:
        raise ValueError("At least one day seed is required.")

    totals = {key: sum(day[key] for day in days) for key in days[0] if key != "final_soc"}
    totals["final_soc"] = days[-1]["final_soc"]
    return totals


def evaluate_chained_policies(weeks=10, days_per_week=7, model_path="results/dqn_model.pt"):
    """Summarize daily metrics and end-of-week SoC for each policy."""
    if weeks < 1 or days_per_week < 1:
        raise ValueError("Weeks and days per week must be positive.")

    results = {}
    for name, policy in _load_policies(model_path).items():
        days = []
        final_socs = []
        for week in range(weeks):
            first_day = week * days_per_week
            seeds = range(first_day, first_day + days_per_week)
            week_days = list(_play_chained_days(policy, seeds, initial_soc=0.5))
            days.extend(week_days)
            final_socs.append(week_days[-1]["final_soc"])
        results[name] = _summarize_days(days, final_socs)
    return results

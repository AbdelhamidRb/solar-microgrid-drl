"""Evaluate the trained DQN and baseline policies on the same days."""

from statistics import mean, pstdev

from .baseline import idle_action, make_random_policy, rule_based_action, run_episode
from .dqn import DQNAgent
from .environment import MicrogridEnv


def evaluate_policies(seeds=range(30), model_path="results/dqn_model.pt"):
    """Return daily means and population reward standard deviations by policy."""
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("At least one evaluation seed is required.")

    agent = DQNAgent()
    agent.load(model_path)

    def greedy_policy(observation):
        return agent.act(observation, epsilon=0.0)

    policies = {
        "DQN": greedy_policy,
        "Rule-based": rule_based_action,
        "Idle": idle_action,
        "Random": make_random_policy(seed=0),
    }
    env = MicrogridEnv()
    results = {}
    try:
        for name, policy in policies.items():
            episodes = [run_episode(env, policy, seed) for seed in seeds]
            rewards = [episode["total_reward"] for episode in episodes]
            results[name] = {
                "reward_mean": mean(rewards),
                "reward_std": pstdev(rewards),
                "grid_cost_dh": mean(episode["grid_cost_dh"] for episode in episodes),
                "grid_import_kwh": mean(episode["grid_import_kwh"] for episode in episodes),
                "unmet_kwh": mean(episode["unmet_kwh"] for episode in episodes),
                "battery_use_kwh": mean(episode["battery_use_kwh"] for episode in episodes),
                "final_soc": mean(episode["final_soc"] for episode in episodes),
            }
    finally:
        env.close()
    return results

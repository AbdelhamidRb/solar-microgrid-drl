from statistics import mean

import pytest

from src.baseline import idle_action, make_random_policy, rule_based_action, run_episode
from src.environment import MicrogridEnv


@pytest.mark.parametrize(
    ("observation", "expected_action"),
    [
        ([13 / 23, 0.5, 1.0, 1 / 3, 0.6], 1),
        ([20 / 23, 0.5, 0.0, 2 / 3, 0.8], 2),
        ([3 / 23, 0.5, 0.0, 0.5 / 3, 0.4], 0),
    ],
    ids=["solar-surplus", "expensive-evening", "cheap-night"],
)
def test_rule_based_action(observation, expected_action):
    assert rule_based_action(observation) == expected_action


def test_random_policy_is_reproducible():
    observation = [0.0, 0.5, 0.0, 0.2, 0.4]
    first_policy = make_random_policy(seed=42)
    second_policy = make_random_policy(seed=42)

    first = [first_policy(observation) for _ in range(24)]
    second = [second_policy(observation) for _ in range(24)]

    assert first == second
    assert set(first) == {0, 1, 2}


def test_run_episode_returns_daily_metrics():
    env = MicrogridEnv()
    metrics = run_episode(env, idle_action, seed=0)

    assert metrics.keys() == {
        "total_reward",
        "grid_cost_dh",
        "grid_import_kwh",
        "unmet_kwh",
        "battery_use_kwh",
        "final_soc",
    }
    assert metrics["grid_cost_dh"] > 0
    assert metrics["grid_import_kwh"] > 0
    assert metrics["battery_use_kwh"] == 0.0
    assert metrics["final_soc"] == env.initial_soc
    assert metrics["total_reward"] == pytest.approx(
        -(metrics["grid_cost_dh"] + 5 * metrics["unmet_kwh"])
    )


def test_rule_based_policy_outperforms_random_over_30_days():
    env = MicrogridEnv()
    random_policy = make_random_policy(seed=0)

    rule_reward = mean(
        run_episode(env, rule_based_action, seed)["total_reward"] for seed in range(30)
    )
    random_reward = mean(
        run_episode(env, random_policy, seed)["total_reward"] for seed in range(30)
    )

    assert rule_reward > random_reward

from pathlib import Path

import pytest

from src.baseline import idle_action
from src.evaluate import evaluate_chained_policies, evaluate_policies, run_chained_days


POLICY_NAMES = ["DQN", "Rule-based", "Idle", "Random"]
METRIC_NAMES = {
    "reward_mean",
    "reward_std",
    "grid_cost_dh",
    "grid_import_kwh",
    "unmet_kwh",
    "battery_use_kwh",
    "final_soc",
}


@pytest.fixture(scope="module")
def checkpoint_path():
    model_path = Path(__file__).resolve().parents[1] / "results" / "dqn_model.pt"
    if not model_path.is_file():
        pytest.skip("Train the DQN checkpoint with scripts/train_dqn.py first.")
    return model_path


@pytest.fixture(scope="module")
def evaluation(checkpoint_path):
    return evaluate_policies(seeds=iter(range(3)), model_path=checkpoint_path)


def test_evaluation_includes_all_policies_with_dqn_first(evaluation):
    assert list(evaluation) == POLICY_NAMES


def test_evaluation_includes_all_metrics_for_each_policy(evaluation):
    for metrics in evaluation.values():
        assert metrics.keys() == METRIC_NAMES
        assert metrics["reward_std"] >= 0
        assert 0 <= metrics["final_soc"] <= 1


def test_trained_dqn_outperforms_random_policy(evaluation):
    assert evaluation["DQN"]["reward_mean"] > evaluation["Random"]["reward_mean"]


def test_idle_keeps_soc_at_half_throughout_the_week():
    observed_socs = []

    def observe_idle(observation):
        observed_socs.append(observation[1])
        return idle_action(observation)

    totals = run_chained_days(observe_idle, range(7))

    assert observed_socs == [0.5] * (7 * 24)
    assert totals["final_soc"] == 0.5
    assert totals["battery_use_kwh"] == 0.0


def test_chained_days_pass_final_soc_to_the_next_day():
    starting_socs = []

    def discharge(observation):
        if observation[0] == 0:
            starting_socs.append(observation[1])
        return 2

    first_day = run_chained_days(discharge, [0])
    starting_socs.clear()
    run_chained_days(discharge, iter([0, 1]))

    assert first_day["final_soc"] < 0.5
    assert starting_socs == pytest.approx([0.5, first_day["final_soc"]])


def test_chained_evaluation_returns_all_policies_and_metrics(checkpoint_path):
    results = evaluate_chained_policies(weeks=1, model_path=checkpoint_path)

    assert list(results) == POLICY_NAMES
    for metrics in results.values():
        assert metrics.keys() == METRIC_NAMES
        assert 0 <= metrics["final_soc"] <= 1
    assert results["Idle"]["reward_std"] > 0

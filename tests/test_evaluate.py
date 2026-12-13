from pathlib import Path

import pytest

from src.evaluate import evaluate_policies


@pytest.fixture(scope="module")
def evaluation():
    model_path = Path(__file__).resolve().parents[1] / "results" / "dqn_model.pt"
    if not model_path.is_file():
        pytest.skip("Train the DQN checkpoint with scripts/train_dqn.py first.")
    return evaluate_policies(seeds=iter(range(3)), model_path=model_path)


def test_evaluation_includes_all_policies_with_dqn_first(evaluation):
    assert list(evaluation) == ["DQN", "Rule-based", "Idle", "Random"]


def test_evaluation_includes_all_metrics_for_each_policy(evaluation):
    for metrics in evaluation.values():
        assert metrics.keys() == {
            "reward_mean",
            "reward_std",
            "grid_cost_dh",
            "grid_import_kwh",
            "unmet_kwh",
            "battery_use_kwh",
            "final_soc",
        }
        assert metrics["reward_std"] >= 0
        assert 0 <= metrics["final_soc"] <= 1


def test_trained_dqn_outperforms_random_policy(evaluation):
    assert evaluation["DQN"]["reward_mean"] > evaluation["Random"]["reward_mean"]

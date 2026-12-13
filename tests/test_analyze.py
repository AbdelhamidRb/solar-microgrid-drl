import pytest

from src.analyze import action_distribution, collect_trace
from src.baseline import idle_action


def test_collect_trace_returns_24_hourly_values_per_key():
    trace = collect_trace(idle_action, seed=0)

    assert trace.keys() == {
        "hour", "solar_kw", "demand_kw", "price", "action", "soc", "grid_import_kwh",
        "unmet_kwh", "reward",
    }
    assert all(isinstance(values, list) and len(values) == 24 for values in trace.values())
    assert trace["hour"] == list(range(24))
    assert trace["action"] == [0] * 24


def test_action_distribution_percentages_sum_to_100():
    def scheduled_action(observation):
        hour = round(observation[0] * 23)
        return (0, 0, 1, 2)[hour // 6]

    distribution = action_distribution(scheduled_action, seeds=range(3))

    assert sum(distribution.values()) == pytest.approx(100)
    assert distribution == pytest.approx({"idle": 50, "charge": 25, "discharge": 25})

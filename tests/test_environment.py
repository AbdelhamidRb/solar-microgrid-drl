import numpy as np
import pytest

from src import environment
from src.environment import MicrogridEnv


def test_reset_returns_a_normalized_observation():
    env = MicrogridEnv(noise=2.0)
    observation, info = env.reset(seed=42)

    assert observation.shape == (5,)
    assert observation.dtype == np.float32
    assert np.all((0 <= observation) & (observation <= 1))
    assert env.observation_space.contains(observation)
    assert observation[:2].tolist() == [0.0, 0.5]
    assert isinstance(info, dict)


@pytest.mark.parametrize("action", [0, 1, 2])
def test_step_returns_gymnasium_result(action):
    env = MicrogridEnv()
    env.reset(seed=42)

    observation, reward, terminated, truncated, info = env.step(action)

    assert env.observation_space.contains(observation)
    assert isinstance(reward, float)
    assert terminated is False
    assert truncated is False
    assert info.keys() == {
        "hour", "soc", "solar_kw", "demand_kw", "price", "grid_import_kwh",
        "unmet_kwh", "cost_dh", "battery_use_kwh",
    }


def test_random_day_stays_in_bounds_and_ends_after_24_steps():
    env = MicrogridEnv(noise=2.0)
    env.reset(seed=42)
    env.action_space.seed(42)

    for hour in range(24):
        observation, _, terminated, truncated, info = env.step(env.action_space.sample())

        assert info["hour"] == hour
        assert 0 <= info["soc"] <= 1
        assert observation[1] == pytest.approx(info["soc"])
        assert env.observation_space.contains(observation)
        assert 0 <= info["grid_import_kwh"] <= env.max_grid_power_kw
        assert terminated is (hour == 23)
        assert truncated is False


def test_observations_stay_in_bounds_over_50_random_days():
    env = MicrogridEnv(noise=1.0)
    env.action_space.seed(42)

    for seed in range(50):
        observation, _ = env.reset(seed=seed)
        assert env.observation_space.contains(observation)

        for _ in range(24):
            observation, _, _, _, _ = env.step(env.action_space.sample())
            assert env.observation_space.contains(observation)


@pytest.mark.parametrize(("action", "expected_soc"), [(1, 0.635), (2, 4 / 9)])
def test_battery_actions_change_soc_with_efficiency(action, expected_soc):
    env = MicrogridEnv(noise=0.0)
    env.reset()

    _, _, _, _, info = env.step(action)

    assert info["soc"] == pytest.approx(expected_soc)


def test_charge_uses_solar_first_and_shares_the_grid_limit(monkeypatch):
    monkeypatch.setattr(environment, "solar_profile", lambda **_: np.full(24, 2.0))
    monkeypatch.setattr(environment, "demand_profile", lambda **_: np.full(24, 1.0))
    monkeypatch.setattr(environment, "price_profile", lambda **_: np.full(24, 1.5))
    env = MicrogridEnv(max_grid_power_kw=1.5)
    env.reset()

    _, reward, _, _, info = env.step(1)

    assert info["grid_import_kwh"] == pytest.approx(1.0)
    assert info["battery_use_kwh"] == pytest.approx(1.8)
    assert reward == pytest.approx(-(1.5 + 0.02 * 1.8))

    monkeypatch.setattr(environment, "solar_profile", lambda **_: np.zeros(24))
    monkeypatch.setattr(environment, "demand_profile", lambda **_: np.full(24, 2.0))
    env.reset()
    _, reward, _, _, info = env.step(1)

    assert info["grid_import_kwh"] == pytest.approx(1.5)
    assert info["unmet_kwh"] == pytest.approx(0.5)
    assert info["battery_use_kwh"] == 0.0
    assert reward == pytest.approx(-(2.25 + 5 * 0.5))


def test_night_charge_serves_demand_before_charging():
    env = MicrogridEnv(noise=0.0)
    env.reset(seed=42)

    _, _, _, _, info = env.step(1)

    assert info["solar_kw"] == 0.0
    assert 0 < info["demand_kw"] < env.max_grid_power_kw
    assert info["unmet_kwh"] == 0.0
    assert info["grid_import_kwh"] == pytest.approx(env.max_grid_power_kw)
    assert info["battery_use_kwh"] == pytest.approx(
        (env.max_grid_power_kw - info["demand_kw"]) * env.efficiency
    )


def test_same_seed_and_actions_produce_same_rewards():
    env = MicrogridEnv()
    actions = [0, 1, 2] * 8

    env.reset(seed=42)
    first = [env.step(action)[1] for action in actions]
    env.reset(seed=42)
    second = [env.step(action)[1] for action in actions]

    assert first == second

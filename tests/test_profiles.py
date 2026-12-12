import numpy as np
import pytest

from src.profiles import demand_profile, price_profile, solar_profile


@pytest.mark.parametrize("profile", [solar_profile, demand_profile, price_profile])
@pytest.mark.parametrize("noise", [0.0, 2.0])
def test_profile_shape_and_nonnegative_values(profile, noise):
    values = profile(noise=noise, seed=42)

    assert isinstance(values, np.ndarray)
    assert values.shape == (24,)
    assert np.all(values >= 0)


def test_solar_profile_peaks_near_midday():
    values = solar_profile(peak_kw=6.0)

    assert values[0] == 0
    assert 11 <= np.argmax(values) <= 15
    assert values.max() == pytest.approx(6.0)


def test_demand_is_higher_in_the_evening_than_at_night():
    values = demand_profile()

    assert values[20] > values[3]


def test_price_is_higher_in_the_evening_than_at_night():
    values = price_profile()

    assert values[20] > values[3]


@pytest.mark.parametrize("profile", [solar_profile, demand_profile, price_profile])
def test_noise_is_reproducible_with_the_same_seed(profile):
    first = profile(noise=0.1, seed=42)
    second = profile(noise=0.1, seed=42)

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, profile())

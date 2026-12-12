"""Simulated hourly solar generation, electricity demand, and prices."""

import numpy as np


def _add_noise(values, noise, seed):
    if noise > 0:
        rng = np.random.default_rng(seed)
        values = values * (1 + rng.normal(0, noise, size=values.shape))
    return np.clip(values, 0, None)


def solar_profile(peak_kw=5.0, noise=0.0, seed=None):
    """Return 24 hourly solar power values in kW, peaking at 13:00.

    Noise is the standard deviation of the relative Gaussian variation.
    """
    hours = np.arange(24)
    sunrise, sunset = 6, 20
    daylight = (hours > sunrise) & (hours < sunset)
    power = np.zeros(24)
    power[daylight] = peak_kw * np.sin(
        np.pi * (hours[daylight] - sunrise) / (sunset - sunrise)
    )
    return _add_noise(power, noise, seed)


def demand_profile(noise=0.0, seed=None):
    """Return 24 hourly demand values in kW with morning and evening peaks.

    Noise is the standard deviation of the relative Gaussian variation.
    """
    hours = np.arange(24)
    morning = 1.0 * np.exp(-0.5 * ((hours - 8) / 1.4) ** 2)
    evening = 1.8 * np.exp(-0.5 * ((hours - 20) / 1.8) ** 2)
    demand = 0.5 + morning + evening
    return _add_noise(demand, noise, seed)


def price_profile(noise=0.0, seed=None):
    """Return 24 hourly electricity prices in DH/kWh.

    Noise is the standard deviation of the relative Gaussian variation.
    """
    # These prices are illustrative and do not represent official ONEE tariffs.
    prices = np.full(24, 0.8)
    prices[7:18] = 1.2
    prices[18:23] = 1.6
    return _add_noise(prices, noise, seed)

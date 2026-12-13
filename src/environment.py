"""Gymnasium environment for one day of solar microgrid operation."""

import gymnasium as gym
import numpy as np

from .profiles import demand_profile, price_profile, solar_profile


class MicrogridEnv(gym.Env):
    """Manage a battery with idle, charge, and discharge actions."""

    HOURS_PER_DAY = 24

    def __init__(
        self,
        battery_capacity_kwh=10.0,
        max_power_kw=2.0,
        efficiency=0.9,
        max_grid_power_kw=2.0,
        initial_soc=0.5,
        noise=0.1,
    ):
        super().__init__()
        if battery_capacity_kwh <= 0:
            raise ValueError("Battery capacity must be positive.")
        if max_power_kw < 0 or max_grid_power_kw < 0:
            raise ValueError("Power limits must be nonnegative.")
        if not 0 < efficiency <= 1:
            raise ValueError("Efficiency must be greater than 0 and at most 1.")
        if not 0 <= initial_soc <= 1:
            raise ValueError("Initial state of charge must be between 0 and 1.")

        self.battery_capacity_kwh = battery_capacity_kwh
        self.max_power_kw = max_power_kw
        self.efficiency = efficiency
        self.max_grid_power_kw = max_grid_power_kw
        self.initial_soc = initial_soc
        self.noise = noise
        self.observation_space = gym.spaces.Box(0, 1, shape=(5,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(3)
        self._hour = self.HOURS_PER_DAY

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Use separate random streams for the three profiles of the same day.
        solar_seed, demand_seed, price_seed = self.np_random.integers(0, 2**32, size=3)
        self._solar = solar_profile(noise=self.noise, seed=solar_seed)
        self._demand = demand_profile(noise=self.noise, seed=demand_seed)
        self._prices = price_profile(noise=self.noise, seed=price_seed)
        self._hour = 0
        self._battery_kwh = self.initial_soc * self.battery_capacity_kwh
        return self._observation(), {}

    def _observation(self):
        # The terminal observation keeps the last hour and the final battery level.
        last_hour = self.HOURS_PER_DAY - 1
        hour = min(self._hour, last_hour)
        values = np.array(
            [
                hour / last_hour,
                self._battery_kwh / self.battery_capacity_kwh,
                self._solar[hour] / 5,
                self._demand[hour] / 3,
                self._prices[hour] / 2,
            ],
            dtype=np.float32,
        )
        # Noisy profiles can exceed their nominal normalization scales.
        return np.clip(values, 0, 1)

    def step(self, action):
        if self._hour >= self.HOURS_PER_DAY:
            raise gym.error.ResetNeeded("Call reset() before starting a new day.")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        hour = self._hour
        solar_kw = float(self._solar[hour])
        demand_kw = float(self._demand[hour])
        price = float(self._prices[hour])

        # Each step lasts one hour, so power in kW gives the same number in kWh.
        solar_to_demand = min(solar_kw, demand_kw)
        remaining_demand = demand_kw - solar_to_demand
        solar_surplus = solar_kw - solar_to_demand
        battery_before = self._battery_kwh
        charge_input = 0.0
        solar_to_battery = 0.0

        if action == 1:
            free_capacity = self.battery_capacity_kwh - battery_before
            charge_input = min(self.max_power_kw, free_capacity / self.efficiency)
            solar_to_battery = min(solar_surplus, charge_input)
        elif action == 2:
            battery_to_demand = min(
                self.max_power_kw, battery_before * self.efficiency, remaining_demand
            )
            self._battery_kwh -= battery_to_demand / self.efficiency
            remaining_demand -= battery_to_demand

        grid_to_demand = min(remaining_demand, self.max_grid_power_kw)
        grid_to_battery = min(
            self.max_grid_power_kw - grid_to_demand, charge_input - solar_to_battery
        )
        grid_import = grid_to_battery + grid_to_demand
        unmet = remaining_demand - grid_to_demand

        self._battery_kwh += (solar_to_battery + grid_to_battery) * self.efficiency
        self._battery_kwh = min(self.battery_capacity_kwh, max(0.0, self._battery_kwh))
        battery_use = abs(self._battery_kwh - battery_before)
        cost = grid_import * price
        reward = -(cost + 5 * unmet + 0.02 * battery_use)
        info = {
            "hour": hour,
            "soc": self._battery_kwh / self.battery_capacity_kwh,
            "solar_kw": solar_kw,
            "demand_kw": demand_kw,
            "price": price,
            "grid_import_kwh": grid_import,
            "unmet_kwh": unmet,
            "cost_dh": cost,
            "battery_use_kwh": battery_use,
        }

        self._hour += 1
        terminated = self._hour == self.HOURS_PER_DAY
        return self._observation(), reward, terminated, False, info

# Deep Reinforcement Learning for Solar Microgrid Energy Management in Morocco

This project simulates a grid-connected solar microgrid in Morocco. Solar generation varies throughout the day, while electricity demand and prices rise in the evening. A battery can store midday solar surplus and supply energy later, reducing grid imports during peak hours. The project trains a Deep Q-Network (DQN) to decide when to charge or discharge and compares it with three reference policies.

## Method

- **Environment.** The Gymnasium environment simulates one day in 24 one-hour steps. The observation contains the hour, battery state of charge (SoC), solar generation, electricity demand, and electricity price, each normalized and clipped to `[0, 1]`. The actions are idle (`0`), charge (`1`), and discharge (`2`). Solar generation serves demand first. The grid serves remaining demand before using any spare import capacity to charge the battery.
- **Battery and grid.** The battery has a capacity of 10 kWh, a maximum charging and discharging power of 2 kW, a one-way efficiency of 0.9 in each direction, and a default initial SoC of 50%. Grid imports are limited to 2 kW.
- **Reward.** Each step rewards lower grid costs, unmet demand, and battery usage.

  ```text
  reward = -(grid_cost_dh + 5 * unmet_demand_kwh + 0.02 * battery_use_kwh)
  ```

  Battery usage is the absolute change in stored energy during the step.

- **DQN.** A `5 → 128 → 128 → 3` network uses ReLU activations in its two hidden layers. The agent uses a replay buffer of 10,000 transitions, a target network synchronized every 10 episodes, and a discount factor of 0.99. The epsilon-greedy exploration rate starts at 1.0 and is multiplied by 0.995 after each episode, with a minimum of 0.05.
- **Baselines.** The rule-based policy charges on solar surplus and discharges when the price is high and demand exceeds solar generation, subject to SoC thresholds. The idle policy leaves the battery inactive. The random policy selects among the three actions with a seeded generator.

## Project structure

```text
solar-microgrid-drl/
├── src/           # Profiles, environment, baselines, DQN, training, evaluation, and analysis
├── scripts/       # Command-line entry points and standalone demos
├── tests/         # Unit and integration tests
├── results/       # Model weights, training history, evaluation tables, and figures
├── requirements.txt
└── README.md
```

## Installation

Python 3.13 was used to verify the project. From the repository root, create a virtual environment.

```sh
python -m venv .venv
```

Activate it in Windows PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, use the following command.

```sh
source .venv/bin/activate
```

Install the dependencies in the activated environment.

```sh
python -m pip install -r requirements.txt
```

## Usage

Run these commands in order from the repository root. On a fresh checkout, tests that need the trained checkpoint are skipped until the training command creates it.

| Command | What it does |
| --- | --- |
| `python -m pytest` | Runs the project test suite. |
| `python scripts/plot_profiles.py` | Saves the simulated solar, demand, and price profiles to `results/profiles.png`. |
| `python scripts/compare_baselines.py` | Prints the three reference policies' daily averages on seeds 0–29. |
| `python scripts/train_dqn.py` | Trains the DQN and saves `results/dqn_model.pt`, `results/training_history.csv`, and `results/training_curve.png`. |
| `python scripts/evaluate.py` | Compares the four policies on independent days and saves `results/evaluation.csv`. |
| `python scripts/evaluate_chained.py` | Compares the four policies on chained weeks and saves `results/evaluation_chained.csv`. |
| `python scripts/analyze.py` | Prints action frequencies and saves `results/policy_comparison.png`, `results/typical_day.png`, and `results/chained_comparison.png`. |

## Evaluation protocol

- **Training and validation.** The default run trains for 2,000 independent daily episodes. Every 100 episodes, the greedy DQN is scored on the 30 validation days with seeds 100–129. The checkpoint with the highest mean validation reward is saved.
- **Independent-day test.** All four policies are evaluated on the same 30 days with seeds 0–29. Each day starts at 50% SoC. The DQN acts greedily with epsilon set to zero.
- **Chained-week test.** All four policies are evaluated on ten weeks of seven days using seeds 0–69. Each week starts at 50% SoC, and the final SoC of each day becomes the initial SoC of the following day within that week.
- **Metrics.** The reports include mean daily reward and its standard deviation, mean daily grid cost (DH), grid imports (kWh), unmet demand (kWh), battery usage (kWh), and mean final SoC. The chained report averages the SoC measured at the end of each week.

## Limitations

- Solar generation, demand, and prices are synthetic. The simulation uses no real measurements, and its illustrative prices have no official ONEE status.
- Training uses independent days with a fixed initial SoC of 50%. The agent encounters carryover between days only in the chained evaluation.
- The battery penalty is small and measures energy cycled. It is a simplified proxy for degradation.
- The evaluation covers a single simulated microgrid with one battery and a fixed grid import limit.

## Future work

- Train on multi-day episodes to account for the value of stored energy across days.
- Use measured solar generation and demand from Moroccan microgrids.
- Replace the fixed battery penalty with a degradation model calibrated to battery data.
- Compare DQN with Proximal Policy Optimization (PPO) and Double DQN under the same evaluation protocol.

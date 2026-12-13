"""Collect random experience and show ten DQN updates."""

import random
import sys
from pathlib import Path

import torch


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dqn import DQNAgent
from src.environment import MicrogridEnv


def main():
    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    env = MicrogridEnv()
    state, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    agent = DQNAgent()

    for _ in range(200):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, _ = env.step(action)
        agent.remember(state, action, reward, next_state, terminated)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

    print(f"Collected {len(agent.buffer)} random transitions (seed {seed})")
    for update in range(1, 11):
        loss = agent.learn()
        print(f"Update {update:2d}  Loss: {loss:.6f}")

    env.close()


if __name__ == "__main__":
    main()

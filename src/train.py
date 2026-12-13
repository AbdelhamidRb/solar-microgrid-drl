"""Train a DQN agent and select its best validation checkpoint."""

import random
from collections import deque
from copy import deepcopy
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .baseline import run_episode
from .dqn import DQNAgent
from .environment import MicrogridEnv


def train_agent(
    episodes=2000,
    seed=42,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay=0.995,
    target_update_every=10,
    eval_every=100,
    model_path="results/dqn_model.pt",
    *,
    progress_callback=None,
):
    """Train on seeded days and return one history entry per episode."""
    if min(episodes, target_update_every, eval_every) < 1:
        raise ValueError("Episode count and update intervals must be positive.")

    random.seed(seed)
    torch.manual_seed(seed)
    day_rng = np.random.default_rng(seed)
    training_env = MicrogridEnv()
    validation_env = MicrogridEnv()
    agent = DQNAgent()

    def greedy_policy(observation):
        return agent.act(observation, epsilon=0.0)

    epsilon = epsilon_start
    recent_rewards = deque(maxlen=100)
    history = []
    best_reward = -float("inf")
    best_weights = None

    for episode in range(1, episodes + 1):
        day_seed = int(day_rng.integers(0, 2**32))
        state, _ = training_env.reset(seed=day_seed)
        episode_reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action = agent.act(state, epsilon)
            next_state, reward, terminated, truncated, _ = training_env.step(action)
            agent.remember(state, action, reward, next_state, terminated)
            agent.learn()
            state = next_state
            episode_reward += reward
        recent_rewards.append(episode_reward)

        if episode % target_update_every == 0:
            agent.update_target()

        eval_reward = None
        # Short runs still need one validation score to select a checkpoint.
        if episode % eval_every == 0 or (episode == episodes and best_weights is None):
            eval_reward = mean(
                run_episode(validation_env, greedy_policy, day)["total_reward"]
                for day in range(100, 130)
            )
            if eval_reward > best_reward:
                best_reward = eval_reward
                best_weights = deepcopy(agent.online.state_dict())

        entry = {
            "episode": episode,
            "epsilon": epsilon,
            "train_reward": mean(recent_rewards),
            "eval_reward": eval_reward,
        }
        history.append(entry)
        if progress_callback is not None:
            progress_callback(entry)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    agent.online.load_state_dict(best_weights)
    agent.save(model_path)
    training_env.close()
    validation_env.close()
    return history

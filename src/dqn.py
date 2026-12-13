"""Deep Q-Network agent and replay buffer for the solar microgrid."""

import random
from copy import deepcopy

import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    """Map five observation values to one Q-value per action."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(5, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 3),
        )

    def forward(self, states):
        return self.layers(states)


class ReplayBuffer:
    """Store recent transitions and sample them uniformly without replacement."""

    def __init__(self, capacity=10_000):
        if capacity <= 0:
            raise ValueError("Replay buffer capacity must be positive.")
        self.capacity = capacity
        self._transitions = []
        self._next_index = 0

    def push(self, state, action, reward, next_state, terminated):
        transition = (
            np.array(state, dtype=np.float32, copy=True),
            action,
            reward,
            np.array(next_state, dtype=np.float32, copy=True),
            terminated,
        )
        if len(self._transitions) < self.capacity:
            self._transitions.append(transition)
        else:
            self._transitions[self._next_index] = transition
        self._next_index = (self._next_index + 1) % self.capacity

    def sample(self, batch_size):
        """Return state tensors shaped (batch_size, 5) and scalar tensors shaped (batch_size,)."""
        transitions = random.sample(self._transitions, batch_size)
        states, actions, rewards, next_states, terminated = zip(*transitions)
        return (
            torch.from_numpy(np.stack(states)),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.from_numpy(np.stack(next_states)),
            torch.tensor(terminated, dtype=torch.bool),
        )

    def __len__(self):
        return len(self._transitions)


class DQNAgent:
    """Learn action values with replay and an explicitly synchronized target."""

    def __init__(self, gamma=0.99, learning_rate=1e-3, batch_size=64, buffer_capacity=10_000):
        self.gamma = gamma
        self.batch_size = batch_size
        self.buffer = ReplayBuffer(buffer_capacity)
        self.online = QNetwork()
        self.target = deepcopy(self.online).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()

    def act(self, state, epsilon):
        """Choose a random action with probability epsilon, otherwise act greedily."""
        if random.random() < epsilon:
            return random.randrange(3)

        with torch.no_grad():
            observation = torch.as_tensor(state, dtype=torch.float32)
            return self.online(observation).argmax().item()

    def remember(self, state, action, reward, next_state, terminated):
        self.buffer.push(state, action, reward, next_state, terminated)

    def learn(self):
        """Take one optimizer step when enough transitions are available."""
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, terminated = self.buffer.sample(self.batch_size)
        chosen_q = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target(next_states).max(dim=1).values
            targets = rewards + self.gamma * next_q.masked_fill(terminated, 0.0)

        loss = self.loss_fn(chosen_q, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def update_target(self):
        """Copy the online weights into the frozen target network."""
        self.target.load_state_dict(self.online.state_dict())

    def save(self, path):
        """Save the online network weights."""
        torch.save(self.online.state_dict(), path)

    def load(self, path):
        """Load the online network weights."""
        self.online.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

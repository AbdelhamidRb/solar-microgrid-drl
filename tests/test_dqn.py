import numpy as np
import pytest
import torch

from src.dqn import DQNAgent, QNetwork, ReplayBuffer


def test_q_network_returns_three_values_per_state():
    assert QNetwork()(torch.zeros(4, 5)).shape == (4, 3)


def test_replay_buffer_keeps_newest_transitions_and_returns_tensors():
    buffer = ReplayBuffer(capacity=3)
    state = np.zeros(5, dtype=np.float32)
    for index in range(5):
        state[0] = index
        buffer.push(state, index % 3, float(index), state + 1, index % 2 == 0)
    state[0] = -1

    assert len(buffer) == 3
    states, actions, rewards, next_states, terminated = buffer.sample(3)
    assert states.shape == next_states.shape == (3, 5)
    assert actions.shape == rewards.shape == terminated.shape == (3,)
    assert states.dtype == next_states.dtype == rewards.dtype == torch.float32
    assert actions.dtype == torch.long
    assert terminated.dtype == torch.bool
    assert sorted(rewards.tolist()) == [2.0, 3.0, 4.0]
    torch.testing.assert_close(states[:, 0], rewards)
    torch.testing.assert_close(next_states, states + 1)


@pytest.mark.parametrize("epsilon", [0, 1])
def test_act_returns_a_valid_action(epsilon):
    agent = DQNAgent()
    state = np.zeros(5, dtype=np.float32)
    greedy_action = agent.online(torch.zeros(5)).argmax().item()

    for _ in range(24):
        action = agent.act(state, epsilon)
        assert action in {0, 1, 2}
        if epsilon == 0:
            assert action == greedy_action


def test_learn_returns_none_until_the_buffer_has_a_batch():
    agent = DQNAgent(batch_size=2)
    state = np.zeros(5, dtype=np.float32)
    agent.remember(state, 0, -1.0, state, True)

    assert agent.learn() is None


def test_learn_updates_online_weights_and_masks_terminal_targets():
    agent = DQNAgent(gamma=0.5, batch_size=2)
    with torch.no_grad():
        for parameter in agent.online.parameters():
            parameter.zero_()
        for parameter in agent.target.parameters():
            parameter.zero_()
        agent.target.layers[-1].bias[2] = 2.0
    online_before = [parameter.detach().clone() for parameter in agent.online.parameters()]
    target_before = [parameter.clone() for parameter in agent.target.parameters()]
    state = np.zeros(5, dtype=np.float32)
    agent.remember(state, 0, 1.0, state, True)
    agent.remember(state, 0, 1.0, state, False)

    loss = agent.learn()

    assert isinstance(loss, float)
    assert loss == pytest.approx((1.0**2 + 2.0**2) / 2)
    assert any(
        not torch.equal(before, after)
        for before, after in zip(online_before, agent.online.parameters())
    )
    for before, after in zip(target_before, agent.target.parameters()):
        assert not after.requires_grad
        torch.testing.assert_close(before, after)


def test_update_target_copies_online_weights():
    agent = DQNAgent()
    with torch.no_grad():
        next(agent.online.parameters()).add_(1)

    agent.update_target()

    for online, target in zip(agent.online.parameters(), agent.target.parameters()):
        torch.testing.assert_close(online, target)
        assert not target.requires_grad


def test_save_and_load_preserve_q_values(tmp_path):
    agent = DQNAgent()
    states = torch.ones(4, 5)
    path = tmp_path / "dqn.pt"
    agent.save(path)

    restored = DQNAgent()
    restored.load(path)

    with torch.no_grad():
        torch.testing.assert_close(restored.online(states), agent.online(states))

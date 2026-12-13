import pytest

from src.train import train_agent


def test_short_training_returns_history_and_saves_model(tmp_path):
    model_path = tmp_path / "results" / "dqn_model.pt"

    history = train_agent(episodes=5, eval_every=5, model_path=model_path)

    assert len(history) == 5
    assert history[0]["epsilon"] == 1.0
    assert history[-1]["epsilon"] == pytest.approx(0.995**4)
    assert all(entry["eval_reward"] is None for entry in history[:-1])
    assert isinstance(history[-1]["eval_reward"], float)
    assert model_path.is_file()

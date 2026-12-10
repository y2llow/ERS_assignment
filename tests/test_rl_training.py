"""Tests for the training loop and epsilon decay."""
import json
from types import SimpleNamespace

import pytest
import train_rl
from src.rl_agent import RLAgent


def test_epsilon_decay():
    agent = RLAgent()
    assert agent.decay_epsilon() == pytest.approx(0.294)
    for _ in range(95):
        agent.decay_epsilon()
    assert agent.epsilon == 0.05


def test_training_loop(tmp_path, monkeypatch):
    (tmp_path / "splits.csv").write_text(
        "scenario,split\nScenario1,training\nScenario2,validation\nScenario3,training\n")
    agent = RLAgent()
    calls = []

    def episode(path, current_agent):
        assert current_agent is agent
        calls.append((path.name, agent.epsilon))
        agent.weights["A0"]["bias"] += 1
        return (SimpleNamespace(episode_reward=1, action_counts={"A0": 1}),
                SimpleNamespace(incidents_total=1, deadlines_met=1,
                                deadlines_met_pct=100, average_response_time=10))

    monkeypatch.setattr(train_rl, "run_episode", episode)
    history = train_rl.train(tmp_path, tmp_path / "out", agent)
    assert [name for name, _ in calls] == ["Scenario1", "Scenario3"]
    assert calls[1][1] == pytest.approx(0.294)
    assert agent.weights["A0"]["bias"] == 2
    assert history[0]["weights"]["A0"]["bias"] == 1
    assert history[1]["weights"]["A0"]["bias"] == 2
    assert [json.loads(line) for line in
            (tmp_path / "out/training_history.jsonl").read_text().splitlines()] == history


def test_missing_training_split(tmp_path):
    (tmp_path / "splits.csv").write_text("scenario,split\nScenario1,validation\n")
    with pytest.raises(ValueError):
        train_rl.training_paths(tmp_path)

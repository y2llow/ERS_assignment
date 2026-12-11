"""Tests for the training loop and epsilon decay."""
import json
from types import SimpleNamespace

import pytest
import train_rl
from src.rl_agent import RLAgent


def test_epsilon_decay():
    agent = RLAgent(epsilon=0.30, epsilon_decay=0.98)
    assert agent.decay_epsilon() == pytest.approx(0.294)
    for _ in range(95):
        agent.decay_epsilon()
    assert agent.epsilon == 0.05


def test_training_loop(tmp_path, monkeypatch):
    (tmp_path / "splits.csv").write_text(
        "scenario,split\nScenario1,training\nScenario2,validation\nScenario3,training\n")
    agent = RLAgent(epsilon=0.30, epsilon_decay=0.98)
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

"""Tests for model persistence and frozen evaluation."""
import json
from copy import deepcopy
from types import SimpleNamespace


def test_model_round_trip(tmp_path):
    agent = RLAgent(alpha=0.02, seed=7)
    agent.weights["A1"]["bias"] = 2.5
    agent.weights["A2"]["time"] = -0.75
    agent.decay_epsilon()
    agent.record_reward("I1", True)
    path = tmp_path / "models" / "rl_model.json"
    agent.save_model(path)
    loaded = RLAgent.load_model(path)
    assert loaded.weights == agent.weights
    assert loaded.actions == agent.actions
    assert loaded.feature_names == agent.feature_names
    for name in ("alpha", "gamma", "epsilon", "epsilon_min", "epsilon_decay", "seed"):
        assert getattr(loaded, name) == getattr(agent, name)
    assert loaded.rewarded_incidents == set()
    assert loaded.episode_reward == loaded.pending_reward == 0
    features = dict.fromkeys(agent.feature_names, 0.5)
    assert loaded.get_q_values(features) == agent.get_q_values(features)
    before = deepcopy(loaded.weights)
    assert loaded.select_action(features, training=False) == "A1"
    loaded.update(features, "A1", -1, terminal=True, training=False)
    assert loaded.weights == before


@pytest.mark.parametrize("field,value", [
    ("version", 2), ("feature_names", []), ("actions", {}),
    ("normalization", {}), ("rewards", {}), ("weights", {}),
    ("hyperparameters", {}),
])
def test_incompatible_model(tmp_path, field, value):
    path = tmp_path / "model.json"
    RLAgent().save_model(path)
    model = json.loads(path.read_text())
    model[field] = value
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError):
        RLAgent.load_model(path)


def test_invalid_weight(tmp_path):
    path = tmp_path / "model.json"
    RLAgent().save_model(path)
    model = json.loads(path.read_text())
    model["weights"]["A0"]["bias"] = float("nan")
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError):
        RLAgent.load_model(path)


def test_training_saves_model(tmp_path, monkeypatch):
    (tmp_path / "splits.csv").write_text("scenario,split\nScenario1,training\n")
    def episode(path, agent):
        agent.weights["A0"]["bias"] = 3.0
        return (SimpleNamespace(episode_reward=1, action_counts={"A0": 1}),
                SimpleNamespace(incidents_total=1, deadlines_met=1,
                                deadlines_met_pct=100, average_response_time=10))
    monkeypatch.setattr(train_rl, "run_episode", episode)
    agent = RLAgent()
    train_rl.train(tmp_path, tmp_path / "out", agent)
    loaded = RLAgent.load_model(tmp_path / "out" / "rl_model.json")
    assert loaded.weights == agent.weights
    assert loaded.epsilon == agent.epsilon


def test_checkpoints(tmp_path, monkeypatch):
    (tmp_path / 'splits.csv').write_text('scenario,split\nA,training\n')
    def episode(path, agent):
        agent.weights['A0']['bias'] = 2
        return (SimpleNamespace(episode_reward=1, action_counts={'A0': 1}),
                SimpleNamespace(incidents_total=1, deadlines_met=1, deadlines_met_pct=100, average_response_time=10))
    monkeypatch.setattr(train_rl, 'run_episode', episode)
    out = tmp_path / 'out'
    train_rl.train(tmp_path, out, RLAgent(), checkpoint_every=1)
    assert RLAgent.load_model(out / 'initial_model.json').weights['A0']['bias'] == 0
    assert RLAgent.load_model(out / 'checkpoints/episode_0001.json').weights['A0']['bias'] == 2
    assert (out / 'splits.csv').exists()

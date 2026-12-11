"""Tests for the initialization of the RL agent."""

from src.rl_agent import RLAgent
from src.responder_allocator import DEFAULT_PRIORITY_WEIGHTS


def test_hyperparameters():
    agent = RLAgent()

    assert agent.alpha == 0.01
    assert agent.gamma == 0.90
    assert agent.epsilon == 0.90
    assert agent.epsilon_min == 0.05
    assert agent.epsilon_decay == 0.999
    assert agent.seed == 42


def test_actions():
    agent = RLAgent()

    assert agent.actions == {
        "A0": DEFAULT_PRIORITY_WEIGHTS,
        "A1": {"Critical": 20, "High": 10, "Medium": 3, "Low": 1},
        "A2": {"Critical": 4, "High": 3, "Medium": 2, "Low": 1},
    }


def test_initial_weights():
    agent = RLAgent()

    assert len(agent.feature_names) == 7
    assert set(agent.weights) == set(agent.actions)

    for weights in agent.weights.values():
        assert weights == dict.fromkeys(agent.feature_names, 0.0)


def test_independent_weights():
    agent = RLAgent()

    agent.weights["A0"]["bias"] = 1.0

    assert agent.weights["A1"]["bias"] == 0.0
    assert RLAgent().weights["A0"]["bias"] == 0.0


def test_reproducibility():
    assert RLAgent(seed=42).rng.random() == RLAgent(seed=42).rng.random()

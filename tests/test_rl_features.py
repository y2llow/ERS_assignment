from types import SimpleNamespace

import pytest

from src.rl_agent import RLAgent


def responder(location='A', capabilities='Medical', free_at=0, shifts=((0, 86400),)):
    return dict(location=location, capabilities=capabilities,
                free_at=free_at, shifts=shifts)


def incident(location='B', required='Medical', deadline=1000, timestamp=0):
    return dict(location=location, required_capability=required,
                deadline=deadline, timestamp=timestamp)


class Planner:
    def __init__(self, routes=None):
        self.routes = routes or {}

    def route(self, start, goal, now):
        time = self.routes.get((start, goal))
        return None if time is None else SimpleNamespace(travel_time=time)


def test_bias():
    assert RLAgent().bias_feature() == 1.0


def test_availability():
    agent = RLAgent()
    roster = [responder(), responder(free_at=200), responder(shifts=((0, 100),))]
    assert agent.availability_feature(roster, 100) == 0.5
    assert agent.availability_feature(roster[2:], 100) == 0.0
    assert agent.availability_feature(roster[1:2], 100) == 0.0
    assert agent.availability_feature([], 100) == 0.0


def test_workload():
    agent = RLAgent()
    assert agent.workload_feature([]) == 0.0
    assert agent.workload_feature([incident()] * 10) == 0.5
    assert agent.workload_feature([incident()] * 30) == 1.0


def test_travel_time():
    agent = RLAgent()
    available = [responder('A'), responder('C'), responder('D', 'Fire')]
    planner = Planner({('A', 'B'): 900, ('C', 'B'): 450, ('D', 'B'): 1})
    assert agent.travel_time_feature([incident()], available, planner, 0) == 0.25
    assert agent.travel_time_feature([incident(), incident('X')], available, planner, 0) == 0.625
    assert agent.travel_time_feature([incident(required='Police')], available, planner, 0) == 1.0
    assert agent.travel_time_feature([incident()], [], planner, 0) == 1.0
    assert agent.travel_time_feature([], available, planner, 0) == 0.0
    assert agent.travel_time_feature([incident()], available, Planner({('A', 'B'): 3600}), 0) == 1.0


def test_urgency():
    agent = RLAgent()
    incidents = [incident(deadline=100), incident(deadline=400), incident(deadline=401)]
    assert agent.urgency_feature(incidents, 100) == pytest.approx(2 / 3)
    assert agent.urgency_feature([], 100) == 0.0


def test_skill_coverage():
    agent = RLAgent()
    available = [responder(), responder(capabilities='Fire;Police')]
    incidents = [incident(required='Medical;Fire'), incident(required='Medical;Rescue')]
    assert agent.skill_coverage_feature(incidents, available) == 0.5
    assert agent.skill_coverage_feature(incidents, []) == 0.0
    assert agent.skill_coverage_feature([], available) == 0.0


def test_time():
    agent = RLAgent()
    assert agent.time_feature(43200) == 0.5
    assert agent.time_feature(90000) == 1.0
    assert agent.time_feature(-1) == 0.0


def test_extract_features():
    agent = RLAgent()
    roster = [responder(), responder('C', 'Fire', free_at=500),
              responder('D', 'Police', shifts=((0, 100),))]
    incidents = [incident(required='Medical;Fire', deadline=400),
                 incident(timestamp=101), incident(deadline=99)]
    features = agent.extract_features(incidents, roster, Planner({('A', 'B'): 900}), 100)
    assert features == pytest.approx(dict(bias=1, availability=0.5,
        workload=0.05, travel_time=0.5, urgency=1, skill_coverage=0,
        time=100 / 86400))
    assert tuple(features) == agent.feature_names
    assert all(0 <= value <= 1 for value in features.values())


def test_empty_state():
    features = RLAgent().extract_features([], [], Planner(), 0)
    assert features['bias'] == 1.0
    assert all(value == 0.0 for name, value in features.items() if name != 'bias')

"""Tests for the linear Q-value function."""

def test_initial_q_values():
    agent = RLAgent()
    features = dict.fromkeys(agent.feature_names, 0.5)
    features["bias"] = 1.0
    assert agent.get_q_values(features) == {"A0": 0.0, "A1": 0.0, "A2": 0.0}


def test_weighted_q_value():
    agent = RLAgent()
    features = dict(zip(agent.feature_names, [1.0, 0.5, 0.25, 0.6, 0.4, 0.8, 0.5]))
    agent.weights["A1"].update(dict(zip(agent.feature_names, [0.2, 0.4, -0.8, -0.5, 1.0, 0.5, 0.2])))
    assert agent.get_q_value(features, "A1") == pytest.approx(0.8)
    assert agent.get_q_values(features) == pytest.approx({"A0": 0.0, "A1": 0.8, "A2": 0.0})


def test_negative_q_value():
    agent = RLAgent()
    features = dict.fromkeys(agent.feature_names, 0.0)
    features["bias"] = 1.0
    agent.weights["A2"]["bias"] = -2.0
    assert agent.get_q_value(features, "A2") == -2.0


def test_invalid_action_and_missing_feature():
    agent = RLAgent()
    features = dict.fromkeys(agent.feature_names, 1.0)
    with pytest.raises(KeyError):
        agent.get_q_value(features, "A3")
    del features["time"]
    with pytest.raises(KeyError):
        agent.get_q_value(features, "A0")

"""Tests for epsilon-greedy action selection."""


def make_features(agent):
    features = dict.fromkeys(agent.feature_names, 0.0)
    features['bias'] = 1.0
    return features


def test_exploitation():
    agent = RLAgent(epsilon=0.0)
    agent.weights['A1']['bias'] = 2.0
    features = make_features(agent)
    assert all(agent.select_action(features) == 'A1' for _ in range(30))


def test_exploration():
    agent = RLAgent(epsilon=1.0)
    agent.weights['A1']['bias'] = 2.0
    features = make_features(agent)
    assert {agent.select_action(features) for _ in range(100)} == set(agent.actions)


def test_tie_breaking():
    agent = RLAgent(epsilon=0.0)
    agent.weights['A0']['bias'] = -1.0
    features = make_features(agent)
    assert {agent.select_action(features) for _ in range(100)} == {'A1', 'A2'}


def test_evaluation():
    agent = RLAgent(epsilon=1.0)
    agent.weights['A2']['bias'] = 2.0
    features = make_features(agent)
    before = {action: weights.copy() for action, weights in agent.weights.items()}
    assert all(agent.select_action(features, training=False) == 'A2' for _ in range(30))
    assert agent.epsilon == 1.0
    assert agent.weights == before


def test_reproducibility():
    a = RLAgent(seed=42)
    b = RLAgent(seed=42)
    features = make_features(a)
    a.weights['A1']['bias'] = b.weights['A1']['bias'] = 1.0
    assert [a.select_action(features) for _ in range(100)] == [
        b.select_action(features) for _ in range(100)
    ]

"""Tests for reward tracking."""


def test_positive_and_negative_rewards():
    agent = RLAgent()
    assert agent.record_reward("I1", True) == 1.0
    assert agent.record_reward("I2", False) == -1.0
    assert agent.episode_reward == 0.0


def test_duplicate_incident():
    agent = RLAgent()
    assert agent.record_reward("I1", True) == 1.0
    assert agent.record_reward("I1", True) == 0.0
    assert agent.record_reward("I1", False) == 0.0
    assert agent.consume_reward() == 1.0
    assert agent.record_reward("I1", True) == 0.0


def test_reward_accumulation():
    agent = RLAgent()
    agent.record_reward("I1", True)
    agent.record_reward("I2", True)
    agent.record_reward("I3", False)
    assert agent.consume_reward() == 1.0
    assert agent.consume_reward() == 0.0
    assert agent.episode_reward == 1.0
    agent.record_reward("I4", False)
    assert agent.consume_reward() == -1.0
    assert agent.episode_reward == 0.0


def test_empty_reward():
    agent = RLAgent()
    assert agent.consume_reward() == 0.0
    assert agent.episode_reward == 0.0


def test_reset_preserves_learning():
    agent = RLAgent()
    agent.weights["A0"]["bias"] = 0.5
    agent.epsilon = 0.15
    agent.record_reward("I1", False)
    agent.reset_reward_tracking()
    assert agent.rewarded_incidents == set()
    assert agent.pending_reward == 0.0
    assert agent.episode_reward == 0.0
    assert agent.weights["A0"]["bias"] == 0.5
    assert agent.epsilon == 0.15
    assert agent.record_reward("I1", True) == 1.0

"""Tests for approximate Q-learning updates."""
from copy import deepcopy

def features(agent, workload=0.0):
    result = dict.fromkeys(agent.feature_names, 0.0)
    result.update(bias=1.0, workload=workload)
    return result

def test_positive_reward():
    agent = RLAgent()
    state = features(agent, 0.5)
    delta = agent.update(state, "A0", 1.0, state)
    assert delta == pytest.approx(1.0)
    assert agent.weights["A0"]["bias"] == pytest.approx(0.01)
    assert agent.weights["A0"]["workload"] == pytest.approx(0.005)
    assert agent.weights["A0"]["time"] == 0.0
    for action in ("A1", "A2"):
        assert all(w == 0.0 for w in agent.weights[action].values())

def test_negative_reward():
    agent = RLAgent()
    state = features(agent)
    assert agent.update(state, "A1", -1.0, state) == -1.0
    assert agent.weights["A1"]["bias"] == pytest.approx(-0.01)

def test_zero_reward_bootstraps_from_best_next_action():
    agent = RLAgent()
    state = features(agent, 0.5)
    next_state = features(agent, 1.0)
    agent.weights["A0"]["bias"] = 0.2
    agent.weights["A1"]["workload"] = 1.0
    agent.weights["A2"]["bias"] = 0.4
    delta = agent.update(state, "A0", 0.0, next_state)
    assert delta == pytest.approx(0.7)
    assert agent.weights["A0"]["bias"] == pytest.approx(0.207)
    assert agent.weights["A0"]["workload"] == pytest.approx(0.0035)

def test_terminal_update():
    agent = RLAgent()
    state = features(agent)
    agent.weights["A0"]["bias"] = 0.5
    agent.weights["A1"]["bias"] = 10.0
    delta = agent.update(state, "A0", -1.0, terminal=True)
    assert delta == pytest.approx(-1.5)
    assert agent.weights["A0"]["bias"] == pytest.approx(0.485)

def test_evaluation_does_not_learn():
    agent = RLAgent()
    state = features(agent)
    before = deepcopy(agent.weights)
    assert agent.update(state, "A0", 1.0, state, training=False) is None
    assert agent.weights == before

def test_missing_next_features():
    agent = RLAgent()
    before = deepcopy(agent.weights)
    with pytest.raises(ValueError):
        agent.update(features(agent), "A0", 1.0)
    assert agent.weights == before


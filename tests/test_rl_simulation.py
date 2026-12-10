"""Integration tests for the RL policy and discrete-event simulation."""
from copy import deepcopy

import pytest

from src.rl_agent import RLAgent
from src.simulation import run_simulation
from src.statistics import compute_statistics
from tests.test_simulation import StubPlanner, resp, inc, data


class RecordingAgent(RLAgent):
    def __init__(self):
        super().__init__(epsilon=0.0)
        self.transitions = []
        self.states = []

    def extract_features(self, incidents, responders, planner, now):
        self.states.append((now, [i['incident_id'] for i in incidents]))
        return super().extract_features(incidents, responders, planner, now)

    def update(self, features, action, reward, next_features=None,
               terminal=False, training=True):
        self.transitions.append((reward, terminal, training))
        return super().update(features, action, reward, next_features,
                              terminal, training)


def test_baseline_and_frozen_a0_match():
    d = data([resp('R1', 'A')], [inc('I1', 'B'), inc('I2', 'C', ts=5)])
    planner = StubPlanner({('A', 'B'): 10, ('B', 'C'): 5})
    agent = RLAgent()
    agent.weights['A0']['bias'] = 1.0
    before = deepcopy(agent.weights)
    baseline = run_simulation(d, planner)
    result = run_simulation(d, planner, rl_agent=agent, training=False)
    assert result.assignments == baseline.assignments
    assert result.unhandled == baseline.unhandled
    assert result.rounds == baseline.rounds
    assert result.log == baseline.log
    assert result.action_counts == {'A0': 2, 'A1': 0, 'A2': 0}
    assert agent.weights == before
    assert result.episode_reward == 2.0


def test_selected_strategy_changes_allocation():
    d = data([resp('R1', 'A')], [inc('high', 'B', prio='High', req=100),
                                inc('critical', 'C', prio='Critical', req=100)])
    planner = StubPlanner({('A', 'B'): 5, ('A', 'C'): 10})
    agent = RLAgent()
    agent.weights['A1']['bias'] = 1.0
    baseline = run_simulation(d, planner)
    result = run_simulation(d, planner, rl_agent=agent, training=False)
    assert baseline.assignments[0].incident_id == 'high'
    assert result.assignments[0].incident_id == 'critical'
    assert result.action_counts['A1'] == 1
    assert result.episode_reward == 0.0


def test_no_decision_without_feasible_team():
    agent = RecordingAgent()
    d = data([resp('R1', 'A')], [inc('I1', 'Z')])
    result = run_simulation(d, StubPlanner({}), rl_agent=agent)
    assert sum(result.action_counts.values()) == 0
    assert result.episode_reward == -1.0
    assert agent.transitions == []
    assert agent.states == []


def test_arrival_reward_not_used_early_and_terminal_update():
    agent = RecordingAgent()
    d = data([resp('R1', 'A', ('Medical',)), resp('R2', 'A', ('Fire',))],
             [inc('I1', 'B'), inc('I2', 'C', ts=5, cap='Fire')])
    result = run_simulation(d, StubPlanner({('A', 'B'): 10, ('A', 'C'): 20}),
                            rl_agent=agent)
    assert agent.states == [(0.0, ['I1']), (5, ['I2'])]
    assert agent.transitions == [(0.0, False, True), (2.0, True, True)]
    assert result.episode_reward == 2.0
    assert agent.pending_reward == 0.0
    assert any(w != 0 for row in agent.weights.values() for w in row.values())


def test_multiple_skills_one_reward_and_episode_reset():
    agent = RecordingAgent()
    d = data([resp('R1', 'A', ('Medical',)), resp('R2', 'A', ('Fire',))],
             [inc('I1', 'B', cap='Medical;Fire'), inc('I2', 'Z')])
    planner = StubPlanner({('A', 'B'): 10})
    result = run_simulation(d, planner, rl_agent=agent)
    assert len(result.assignments) == 2
    assert agent.rewarded_incidents == {'I1', 'I2'}
    stats = compute_statistics(d.incidents, result)
    assert result.episode_reward == 2 * stats.deadlines_met - stats.incidents_total
    before = deepcopy(agent.weights)
    again = run_simulation(d, planner, rl_agent=agent, training=False)
    assert again.episode_reward == 0.0
    assert agent.rewarded_incidents == {'I1', 'I2'}
    assert agent.weights == before


def test_rewards_before_first_action_not_assigned_to_it():
    agent = RecordingAgent()
    d = data([resp('R1', 'A')], [inc('I1', 'Z', deadline=2), inc('I2', 'B', ts=5)])
    result = run_simulation(d, StubPlanner({('A', 'B'): 10}), rl_agent=agent)
    assert result.episode_reward == 0.0
    assert agent.transitions == [(1.0, True, True)]


def test_shift_start_is_decision_moment():
    agent = RecordingAgent()
    r = dict(resp('R1', 'A'), shifts=[(20, 100)])
    d = data([r], [inc('I1', 'B')])
    result = run_simulation(d, StubPlanner({('A', 'B'): 5}), rl_agent=agent)
    assert agent.states == [(20, ['I1'])]
    assert result.episode_reward == 1.0

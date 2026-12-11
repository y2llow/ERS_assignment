import json
from types import SimpleNamespace

import pytest
import evaluate_rl as ev
from src.rl_agent import RLAgent


def test_validation_paths(tmp_path):
    f = tmp_path / 'splits.csv'
    f.write_text('scenario,split\nA,training\nB,validation\n')
    assert ev.validation_paths(tmp_path) == [tmp_path / 'B']
    f.write_text('scenario,split\nA,training\nA,validation\n')
    with pytest.raises(ValueError):
        ev.validation_paths(tmp_path)


def test_metrics_multiple_responders():
    incidents = [{'incident_id': 'I1', 'priority': 'High', 'deadline': 100},
                 {'incident_id': 'I2', 'priority': 'Low', 'deadline': 100}]
    assignments = [SimpleNamespace(incident_id='I1', responder_id=r, arrival_time=t, response_time=t) for r,t in [('R1',20),('R2',40)]]
    result = SimpleNamespace(assignments=assignments, unhandled=[], action_counts={'A0': 1})
    m = ev.metrics(incidents, result)
    assert m['met'] == 1 and m['missed'] == 1
    assert m['average_response_time'] == 40
    assert m['by_priority']['High']['met_pct'] == 100
    assert m['by_priority']['Low']['met_pct'] == 0


def test_aggregate_weighted():
    a = {'total': 2, 'met': 1, 'handled': 1, 'average_response_time': 10, 'by_priority': {}, 'action_counts': {'A0': 1}}
    b = {'total': 8, 'met': 3, 'handled': 3, 'average_response_time': 30, 'by_priority': {}, 'action_counts': {'A0': 2}}
    result = ev.aggregate([a,b])
    assert result['met_pct'] == 40
    assert result['average_response_time'] == 25
    assert result['action_counts'] == {'A0': 3}
    assert ev.aggregate([])['met_pct'] is None


def test_evaluate_frozen(tmp_path, monkeypatch):
    (tmp_path / 'splits.csv').write_text('scenario,split\nA,training\nB,validation\n')
    model = tmp_path / 'model.json'
    RLAgent().save_model(model)
    calls = []
    def episode(path, agent=None):
        calls.append((path.name, agent is not None))
        if agent is not None:
            assert agent.epsilon == 0
        return {'total': 2, 'handled': 1, 'met': 1, 'missed': 1, 'met_pct': 50, 'missed_pct': 50, 'average_response_time': 10, 'by_priority': {}, 'action_counts': {}, 'reward': 0}
    monkeypatch.setattr(ev, 'run_episode', episode)
    summary = ev.evaluate(tmp_path, model, tmp_path / 'out')
    assert calls == [('B',False), ('B',True)]
    assert summary['difference']['met_pct_points'] == 0
    assert json.loads((tmp_path / 'out/evaluation_summary.json').read_text()) == summary
    assert (tmp_path / 'out/evaluation_days.csv').exists()
    def mutate(path, agent=None):
        if agent is not None:
            agent.weights['A0']['bias'] += 1
        return episode(path, agent)
    monkeypatch.setattr(ev, 'run_episode', mutate)
    with pytest.raises(RuntimeError, match='Frozen'):
        ev.evaluate(tmp_path, model, tmp_path / 'out')


def test_independent_evaluation_paths(tmp_path):
    manifest = tmp_path / 'splits.csv'
    manifest.write_text('scenario,split\nA,training\nB,validation\nC,evaluation\n')
    assert ev.evaluation_paths(tmp_path, 'evaluation') == [tmp_path / 'C']
    manifest.write_text('scenario,split\nC,validation\nC,evaluation\n')
    with pytest.raises(ValueError):
        ev.evaluation_paths(tmp_path, 'evaluation')

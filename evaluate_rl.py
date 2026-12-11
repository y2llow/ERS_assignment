"""Compare a frozen RL policy and the baseline on a selected held-out split."""
import argparse
import csv
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

from src.data_loader import load_scenario
from src.road_reasoning import RoadConditionModel
from src.traffic_model import TrafficModel
from src.route_planner import RoutePlanner
from src.simulation import run_simulation
from src.statistics import compute_statistics
from src.rl_agent import RLAgent


def evaluation_paths(scenarios_dir, split="validation"):
    if split not in ("validation", "evaluation"):
        raise ValueError("Expected validation or evaluation split")
    root = Path(scenarios_dir)
    with (root / 'splits.csv').open(newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    paths = [root / r['scenario'] for r in rows if r['split'] == split]
    training = { (root / r['scenario']).resolve() for r in rows if r['split'] != split }
    resolved = {p.resolve() for p in paths}
    if not paths or len(resolved) != len(paths) or resolved & training:
        raise ValueError('Missing, duplicate or overlapping evaluation scenarios')
    return paths


def validation_paths(scenarios_dir):
    return evaluation_paths(scenarios_dir, "validation")


def percentage(n, total):
    return 100 * n / total if total else None


def metrics(incidents, result):
    stats = compute_statistics(incidents, result)
    last = {}
    for a in result.assignments:
        last[a.incident_id] = max(last.get(a.incident_id, float('-inf')), a.arrival_time)
    priorities = {}
    for i in incidents:
        p = priorities.setdefault(i['priority'], {'total': 0, 'met': 0})
        p['total'] += 1
        p['met'] += int(last.get(i['incident_id'], float('inf')) <= i['deadline'] + 1e-9)
    for p in priorities.values():
        p['met_pct'] = percentage(p['met'], p['total'])
    missed = stats.incidents_total - stats.deadlines_met
    return {'total': stats.incidents_total, 'handled': stats.incidents_handled,
            'met': stats.deadlines_met, 'missed': missed,
            'met_pct': stats.deadlines_met_pct,
            'missed_pct': percentage(missed, stats.incidents_total),
            'average_response_time': stats.average_response_time,
            'by_priority': priorities, 'action_counts': dict(result.action_counts),
            'reward': stats.deadlines_met - missed}


def run_episode(path, agent=None):
    data = load_scenario(path)
    planner = RoutePlanner(data.city_graph, RoadConditionModel.from_scenario(data),
                           TrafficModel.from_scenario(data))
    result = run_simulation(data, planner, rl_agent=agent, training=False)
    row = metrics(data.incidents, result)
    if agent is not None and result.episode_reward != row['reward']:
        raise RuntimeError('RL reward does not match deadline statistics')
    return row


def aggregate(rows):
    total = sum(r['total'] for r in rows)
    met = sum(r['met'] for r in rows)
    handled = sum(r['handled'] for r in rows)
    response_sum = sum(r['average_response_time'] * r['handled'] for r in rows if r['handled'])
    priorities = {}
    actions = Counter()
    for row in rows:
        actions.update(row['action_counts'])
        for name, p in row['by_priority'].items():
            dest = priorities.setdefault(name, {'total': 0, 'met': 0})
            dest['total'] += p['total']
            dest['met'] += p['met']
    for p in priorities.values():
        p['met_pct'] = percentage(p['met'], p['total'])
    return {'total': total, 'handled': handled, 'met': met, 'missed': total-met,
            'met_pct': percentage(met, total), 'missed_pct': percentage(total-met, total),
            'average_response_time': response_sum / handled if handled else None,
            'by_priority': priorities, 'action_counts': dict(actions), 'reward': 2*met-total}


def evaluate(scenarios_dir, model, output, limit=None, split="validation"):
    paths = evaluation_paths(scenarios_dir, split)
    if limit is not None:
        if limit < 1:
            raise ValueError('limit must be positive')
        paths = paths[:limit]
    agent = RLAgent.load_model(model)
    agent.epsilon = 0.0
    frozen = deepcopy(agent.weights)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, path in enumerate(paths, 1):
        baseline = run_episode(path)
        rl = run_episode(path, agent)
        if agent.weights != frozen or agent.epsilon != 0.0:
            raise RuntimeError('Frozen policy changed during evaluation')
        if baseline['total'] != rl['total']:
            raise RuntimeError('Different incident counts for paired evaluation')
        rows.append({'scenario': path.name, 'baseline': baseline, 'rl': rl})
        print(f"{index}/{len(paths)} {path.name}: baseline={baseline['met']}/{baseline['total']}, RL={rl['met']}/{rl['total']}", flush=True)
    summary = {mode: aggregate([r[mode] for r in rows]) for mode in ('baseline', 'rl')}
    b, r = summary['baseline'], summary['rl']
    summary['difference'] = {
        'met_pct_points': r['met_pct'] - b['met_pct'] if b['met_pct'] is not None else None,
        'met': r['met'] - b['met'],
        'average_response_time': r['average_response_time'] - b['average_response_time'] if r['average_response_time'] is not None and b['average_response_time'] is not None else None,
    }
    summary['scenario_count'] = len(rows)
    summary['model'] = str(model)
    summary['seed'] = agent.seed
    summary['split'] = split
    (output / 'evaluation_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    (output / 'evaluation_days.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    fields = ['scenario', 'mode', 'total', 'handled', 'met', 'missed', 'met_pct', 'missed_pct', 'average_response_time', 'reward']
    with (output / 'evaluation_days.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            for mode in ('baseline', 'rl'):
                writer.writerow({'scenario': row['scenario'], 'mode': mode, **{k: row[mode][k] for k in fields[2:]}})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', default='output/scenarios')
    parser.add_argument('--model', default='output/rl_training/rl_model.json')
    parser.add_argument('--output', default='output/rl_evaluation')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--split', choices=['validation', 'evaluation'], default='validation')
    args = parser.parse_args()
    evaluate(args.scenarios, args.model, args.output, args.limit, args.split)


if __name__ == '__main__':
    main()

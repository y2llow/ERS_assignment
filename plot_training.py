"""Plot real training history; no synthetic measurements."""
import argparse
import json
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [json.loads(line) for line in (args.run / 'training_history.jsonl').read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('Empty training history')
    episodes = [r['episode'] for r in rows]
    def plot(name, ylabel, series):
        fig, ax = plt.subplots(figsize=(10, 5))
        for label, values in series.items():
            ax.plot(episodes, values, label=label)
        ax.set(xlabel='Episode', ylabel=ylabel, title=name.replace('_', ' ').title())
        ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
        fig.savefig(args.run / (name + '.png'), dpi=150)
        plt.close(fig)
    rewards = [r['reward'] for r in rows]
    plot('training_reward', 'Reward', {'Daily reward': rewards, 'Rolling mean (20 days)': [mean(rewards[max(0,i-19):i+1]) for i in range(len(rows))]})
    plot('training_deadlines', 'Deadlines met (%)', {'Daily rate': [r['deadlines_met_pct'] for r in rows], 'Rolling rate (20 days)': [100 * sum(r['deadlines_met'] for r in rows[max(0,i-19):i+1]) / max(1,sum(r['incidents_total'] for r in rows[max(0,i-19):i+1])) for i in range(len(rows))]})
    plot('training_epsilon', 'Epsilon', {'Exploration': [r['epsilon_used'] for r in rows]})
    for action in rows[0]['weights']:
        plot('weights_' + action, 'Q-weight', {feature: [r['weights'][action][feature] for r in rows] for feature in rows[0]['weights'][action]})
    plot('training_actions', 'Share of decisions', {a: [r['action_counts'].get(a,0)/max(1,sum(r['action_counts'].values())) for r in rows] for a in rows[0]['weights']})

if __name__ == '__main__':
    main()

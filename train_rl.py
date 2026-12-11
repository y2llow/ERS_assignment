"""Train approximate Q-learning on the training split only."""

import argparse
import csv
import json
from pathlib import Path

from src.data_loader import load_scenario
from src.road_reasoning import RoadConditionModel
from src.traffic_model import TrafficModel
from src.route_planner import RoutePlanner
from src.simulation import run_simulation
from src.statistics import compute_statistics
from src.rl_agent import RLAgent


def training_paths(scenarios_dir):
    root = Path(scenarios_dir)
    with (root / "splits.csv").open(newline="", encoding="utf-8-sig") as file:
        paths = [root / row["scenario"] for row in csv.DictReader(file)
                 if row["split"] == "training"]
    if not paths:
        raise ValueError("No training scenarios in splits.csv")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate training scenarios in splits.csv")
    return paths


def run_episode(path, agent):
    data = load_scenario(path)
    road = RoadConditionModel.from_scenario(data)
    traffic = TrafficModel.from_scenario(data)
    planner = RoutePlanner(data.city_graph, road, traffic)
    result = run_simulation(data, planner, rl_agent=agent, training=True)
    return result, compute_statistics(data.incidents, result)


def train(scenarios_dir, output, agent, limit=None, checkpoint_every=25):
    paths = training_paths(scenarios_dir)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        paths = paths[:limit]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    agent.save_model(output / "initial_model.json")
    (output / "splits.csv").write_bytes((Path(scenarios_dir) / "splits.csv").read_bytes())
    history = []
    with (output / "training_history.jsonl").open("w", encoding="utf-8") as file:
        for episode, path in enumerate(paths, 1):
            epsilon_used = agent.epsilon
            result, stats = run_episode(path, agent)
            agent.decay_epsilon()
            row = {
                "episode": episode, "scenario": path.name,
                "epsilon_used": epsilon_used, "epsilon_next": agent.epsilon,
                "reward": result.episode_reward,
                "incidents_total": stats.incidents_total,
                "deadlines_met": stats.deadlines_met,
                "deadlines_met_pct": stats.deadlines_met_pct,
                "average_response_time": stats.average_response_time,
                "action_counts": dict(result.action_counts),
                "weights": {a: dict(w) for a, w in agent.weights.items()},
            }
            file.write(json.dumps(row, allow_nan=False) + "\n")
            file.flush()
            history.append(row)
            if episode % checkpoint_every == 0:
                agent.save_model(output / "checkpoints" / f"episode_{episode:04d}.json")
            print(f"Episode {episode}/{len(paths)} ({path.name}): "
                  f"reward={result.episode_reward}, epsilon={epsilon_used:.4f}, "
                  f"deadlines={stats.deadlines_met}/{stats.incidents_total}", flush=True)
    agent.save_model(output / "rl_model.json")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", default="output/scenarios")
    parser.add_argument("--output", default="output/rl_training")
    parser.add_argument("--limit", type=int, help="Train on only the first N training days")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epsilon", type=float,
                        help="Override the initial exploration rate")
    parser.add_argument("--epsilon-decay", type=float,
                        help="Override the exploration multiplier per episode")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    args = parser.parse_args()
    options = {}
    if args.epsilon is not None:
        if not 0 <= args.epsilon <= 1:
            parser.error("epsilon must be in [0, 1]")
        options["epsilon"] = args.epsilon
    if args.epsilon_decay is not None:
        if not 0 < args.epsilon_decay <= 1:
            parser.error("epsilon-decay must be in (0, 1]")
        options["epsilon_decay"] = args.epsilon_decay
    train(args.scenarios, args.output, RLAgent(seed=args.seed, **options), args.limit, args.checkpoint_every)


if __name__ == "__main__":
    main()

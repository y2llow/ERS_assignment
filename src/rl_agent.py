"""Reinforcement learning agent using approximate Q-learning."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from src.duty import on_duty, skills

from src.responder_allocator import DEFAULT_PRIORITY_WEIGHTS


WORKLOAD_LIMIT = 20
TRAVEL_TIME_LIMIT = 1800.0
URGENCY_THRESHOLD = 300.0
DAY_SECONDS = 86400.0
REWARD_MET = 1.0
REWARD_MISSED = -1.0
_EPS = 1e-9


class RLAgent:
    """Learns which allocation strategy to use."""

    def __init__(
        self,
        alpha: float = 0.01,
        gamma: float = 0.90,
        epsilon: float = 0.90,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.999,
        seed: int = 42,
    ):
        # Hyperparameters
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Reward tracking for the current episode
        self.reset_reward_tracking()

        # Reproducible random generator
        self.seed = seed
        self.rng = random.Random(seed)

        # Available allocation strategies
        self.actions = {
            "A0": dict(DEFAULT_PRIORITY_WEIGHTS),
            "A1": {
                "Critical": 20.0,
                "High": 10.0,
                "Medium": 3.0,
                "Low": 1.0,
            },
            "A2": {
                "Critical": 4.0,
                "High": 3.0,
                "Medium": 2.0,
                "Low": 1.0,
            },
        }

        # State features
        self.feature_names = (
            "bias",
            "availability",
            "workload",
            "travel_time",
            "urgency",
            "skill_coverage",
            "time",
        )

        # Separate learnable weights for each action
        self.weights = {
            action: {
                feature: 0.0
                for feature in self.feature_names
            }
            for action in self.actions
        }

    @staticmethod
    def _normalize(value, limit):
        return max(0.0, min(value / limit, 1.0))

    @staticmethod
    def _available_responders(responders, now):
        return [r for r in responders
                if on_duty(r, now) and r["free_at"] <= now + _EPS]

    def bias_feature(self):
        return 1.0

    def availability_feature(self, responders, now):
        duty = [r for r in responders if on_duty(r, now)]
        if not duty:
            return 0.0
        return len(self._available_responders(duty, now)) / len(duty)

    def workload_feature(self, incidents):
        return self._normalize(len(incidents), WORKLOAD_LIMIT)

    def travel_time_feature(self, incidents, available, planner, now):
        if not incidents:
            return 0.0

        total = 0.0
        route_cache = {}
        for incident in incidents:
            required = skills(incident["required_capability"])
            best = 1.0  # No suitable reachable responder: maximum penalty.
            for responder in available:
                if not required & skills(responder["capabilities"]):
                    continue
                key = (responder["location"], incident["location"])
                if key not in route_cache:
                    route_cache[key] = planner.route(*key, now)
                route = route_cache[key]
                if route is not None and math.isfinite(route.travel_time):
                    best = min(best, self._normalize(
                        route.travel_time, TRAVEL_TIME_LIMIT))
            total += best
        return total / len(incidents)

    def urgency_feature(self, incidents, now):
        if not incidents:
            return 0.0
        urgent = sum(0 <= i["deadline"] - now <= URGENCY_THRESHOLD
                     for i in incidents)
        return urgent / len(incidents)

    def skill_coverage_feature(self, incidents, available):
        if not incidents or not available:
            return 0.0
        available_skills = set().union(
            *(skills(r["capabilities"]) for r in available))
        covered = sum(skills(i["required_capability"]) <= available_skills
                      for i in incidents)
        return covered / len(incidents)

    def time_feature(self, now):
        return self._normalize(now, DAY_SECONDS)

    def extract_features(self, incidents, responders, planner, now):
        """Use only released, pending incidents and current responder state."""
        incidents = [i for i in incidents
                     if i["timestamp"] <= now + _EPS
                     and i["deadline"] >= now - _EPS]
        available = self._available_responders(responders, now)
        return {
            "bias": self.bias_feature(),
            "availability": self.availability_feature(responders, now),
            "workload": self.workload_feature(incidents),
            "travel_time": self.travel_time_feature(
                incidents, available, planner, now),
            "urgency": self.urgency_feature(incidents, now),
            "skill_coverage": self.skill_coverage_feature(incidents, available),
            "time": self.time_feature(now),
        }

    def get_q_value(self, features, action):
        """Return the linear Q-value for one allocation strategy."""
        return sum(
            self.weights[action][feature] * features[feature]
            for feature in self.feature_names
        )

    def get_q_values(self, features):
        """Return the Q-values for all allocation strategies."""
        return {
            action: self.get_q_value(features, action)
            for action in self.actions
        }

    def select_action(self, features, training=True):
        """Select an action using epsilon-greedy; evaluation is greedy."""
        if training and self.rng.random() < self.epsilon:
            return self.rng.choice(list(self.actions))

        q_values = self.get_q_values(features)
        best_value = max(q_values.values())
        best_actions = [
            action for action, value in q_values.items()
            if value == best_value
        ]
        return self.rng.choice(best_actions)

    def record_reward(self, incident_id, deadline_met):
        """Record one final outcome per incident, not per responder."""
        if incident_id in self.rewarded_incidents:
            return 0.0

        reward = REWARD_MET if deadline_met else REWARD_MISSED
        self.rewarded_incidents.add(incident_id)
        self.pending_reward += reward
        self.episode_reward += reward
        return reward

    def consume_reward(self):
        """Return the accumulated reward since the previous consumption."""
        reward = self.pending_reward
        self.pending_reward = 0.0
        return reward

    def reset_reward_tracking(self):
        """Clear episode-specific rewards without changing learned weights."""
        self.rewarded_incidents = set()
        self.pending_reward = 0.0
        self.episode_reward = 0.0

    def update(self, features, action, reward, next_features=None,
               terminal=False, training=True):
        """Apply one approximate Q-learning update; return the TD error."""
        if not training:
            return None

        current_q = self.get_q_value(features, action)
        if terminal:
            next_q = 0.0
        else:
            if next_features is None:
                raise ValueError("next_features required for non-terminal update")
            next_q = max(self.get_q_values(next_features).values())

        difference = reward + self.gamma * next_q - current_q
        for feature in self.feature_names:
            self.weights[action][feature] += (
                self.alpha * difference * features[feature]
            )
        return difference

    def decay_epsilon(self):
        """Reduce exploration after one training episode."""
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)
        return self.epsilon

    @staticmethod
    def _model_config():
        return {
            "normalization": {
                "workload_limit": WORKLOAD_LIMIT,
                "travel_time_limit": TRAVEL_TIME_LIMIT,
                "urgency_threshold": URGENCY_THRESHOLD,
                "day_seconds": DAY_SECONDS,
            },
            "rewards": {"met": REWARD_MET, "missed": REWARD_MISSED},
        }

    def save_model(self, path):
        """Save the learned policy and its configuration as JSON."""
        model = {
            "version": 1,
            "hyperparameters": {
                name: getattr(self, name)
                for name in ("alpha", "gamma", "epsilon", "epsilon_min",
                             "epsilon_decay", "seed")
            },
            "feature_names": list(self.feature_names),
            "actions": self.actions,
            "weights": self.weights,
            **self._model_config(),
        }
        path = Path(path)
        content = json.dumps(model, indent=2, allow_nan=False) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    @classmethod
    def load_model(cls, path):
        """Load a compatible policy with fresh episode tracking and RNG."""
        model = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(model, dict) or model.get("version") != 1:
            raise ValueError("Unsupported model version")

        params = model.get("hyperparameters")
        names = {"alpha", "gamma", "epsilon", "epsilon_min", "epsilon_decay", "seed"}
        if not isinstance(params, dict) or set(params) != names:
            raise ValueError("Invalid hyperparameters")
        if type(params["seed"]) is not int:
            raise ValueError("Invalid seed")
        for name in names - {"seed"}:
            value = params[name]
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"Invalid hyperparameter: {name}")

        agent = cls(**params)
        if model.get("feature_names") != list(agent.feature_names):
            raise ValueError("Incompatible feature names")
        if model.get("actions") != agent.actions:
            raise ValueError("Incompatible allocation strategies")
        for name, value in agent._model_config().items():
            if model.get(name) != value:
                raise ValueError(f"Incompatible model configuration: {name}")

        weights = model.get("weights")
        if not isinstance(weights, dict) or set(weights) != set(agent.actions):
            raise ValueError("Invalid action weights")
        for action, values in weights.items():
            if not isinstance(values, dict) or set(values) != set(agent.feature_names):
                raise ValueError(f"Invalid feature weights for {action}")
            if any(type(w) not in (int, float) or not math.isfinite(w)
                   for w in values.values()):
                raise ValueError(f"Non-finite or invalid weight for {action}")
        agent.weights = weights
        return agent

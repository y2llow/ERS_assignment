"""Reinforcement learning agent using approximate Q-learning."""

from __future__ import annotations

import random

from src.responder_allocator import DEFAULT_PRIORITY_WEIGHTS


class RLAgent:
    """Learns which allocation strategy to use."""

    def __init__(
        self,
        alpha: float = 0.01,
        gamma: float = 0.90,
        epsilon: float = 0.30,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.98,
        seed: int = 42,
    ):
        # Hyperparameters
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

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
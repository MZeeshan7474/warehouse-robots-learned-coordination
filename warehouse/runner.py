"""One small wrapper so scripts can drive either control method the same way.

Copyright (c) 2026 Muhammad Zeeshan Younas
"""
from __future__ import annotations

import numpy as np

from .env import WarehouseEnv
from .hybrid import N_OPTIONS, OBS_DIM, HybridController
from .planner import RuleBasedPlanner
from .policy import ActorCritic

TITLES = {"rule_based": "Rule-based planner", "hybrid": "Learned hybrid policy"}


class Runner:
    """Builds a warehouse and steps it with the chosen method."""

    def __init__(self, method: str, n_robots: int, seed: int = 0,
                 model_path: str = "models/hybrid_policy.npz"):
        self.method = method
        self.env = WarehouseEnv(n_robots=n_robots, seed=seed)
        if method == "rule_based":
            self.planner = RuleBasedPlanner(self.env, seed=seed)
        elif method == "hybrid":
            self.ctrl = HybridController(self.env, seed=seed)
            self.model = ActorCritic.load(model_path, OBS_DIM, N_OPTIONS)
            self.rng = np.random.default_rng(seed)
        else:
            raise ValueError(f"unknown method: {method}")

    @property
    def title(self) -> str:
        return f"{TITLES[self.method]}, {self.env.n_robots} robots"

    def step(self) -> dict:
        if self.method == "rule_based":
            return self.env.step(self.planner.act())
        self.ctrl.prepare()
        options, _ = self.model.act(self.ctrl.observe(), self.rng)
        return self.env.step(self.ctrl.act(options))

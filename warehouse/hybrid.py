"""Hybrid controller: A* gives the route, a learned policy makes the decisions.

Copyright (c) 2026 Muhammad Zeeshan Younas

Every robot keeps an A* path to its target, exactly as in the rule-based
planner. At each step a policy picks one option per robot:

    FOLLOW        take the next step of the current path
    WAIT          hold position
    REROUTE_NEAR  replan around robots within 4 cells, then follow
    REROUTE_FAR   replan around robots within 8 cells, then follow
    GIVE_WAY      step aside into a free neighbouring cell

The rule-based planner is one fixed way of choosing among these options
(follow, and after a few blocked steps reroute or give way). The learned policy
chooses from what each robot sees around it.

Safety net: a robot that has been blocked for ``safety_after`` steps falls back
to the rule (reroute, or step aside). The policy sees only a few cells around
each robot, so in rare cases it can not tell that it is at the end of a jam.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional

import numpy as np

from .env import MOVES, PICKING, SHELF, STAY, TO_SHELF, TO_STATION, RETURNING, Cell, WarehouseEnv
from .planner import astar

FOLLOW, WAIT, REROUTE_NEAR, REROUTE_FAR, GIVE_WAY = range(5)
OPTION_NAMES = ["follow", "wait", "reroute near", "reroute far", "give way"]
N_OPTIONS = 5
LOOKAHEAD = 6
OBS_DIM = 37


def _dist(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class HybridController:
    def __init__(self, env: WarehouseEnv, seed: int = 0, safety_after: int = 10):
        self.env = env
        self.safety_after = safety_after   # 0 switches the safety net off
        self.safety_count = 0
        self.decisions = 0
        self.rng = random.Random(seed)
        self.paths: Dict[int, List[Cell]] = {}
        self.goals: Dict[int, Optional[Cell]] = {}
        self.since_reroute = [99] * env.n_robots
        self.option_counts = [0] * N_OPTIONS
        # one-cell-wide aisle cells: shelves (or the wall) on both sides
        self.aisle = set()
        for r in range(env.height):
            for c in range(env.width):
                if env.grid[r][c] == SHELF:
                    continue
                left = c == 0 or env.grid[r][c - 1] == SHELF
                right = c == env.width - 1 or env.grid[r][c + 1] == SHELF
                if left and right:
                    self.aisle.add((r, c))

    # ------------------------------------------------------------------ paths
    def prepare(self) -> None:
        """Make sure every robot with a target holds a valid path."""
        env = self.env
        for r in env.robots:
            goal = env.target(r)
            if goal is None or r.pos == goal:
                self.paths[r.id] = []
                self.goals[r.id] = None
                continue
            path = self.paths.get(r.id) or []
            while path and path[0] == r.pos:
                path.pop(0)
            adjacent = bool(path) and _dist(path[0], r.pos) == 1
            if self.goals.get(r.id) != goal or not adjacent:
                path = astar(env, r, goal) or []
                self.goals[r.id] = goal
            self.paths[r.id] = path

    def active(self) -> np.ndarray:
        """True for robots that have a decision to make this step."""
        return np.array([bool(self.paths.get(r.id)) and r.state != PICKING
                         for r in self.env.robots])

    def path_lengths(self) -> np.ndarray:
        return np.array([len(self.paths.get(r.id) or []) for r in self.env.robots], dtype=np.float32)

    # ------------------------------------------------------------ observation
    def observe(self) -> np.ndarray:
        """Local observation for every robot, shape (n_robots, OBS_DIM)."""
        env = self.env
        robots = env.robots
        n = len(robots)
        obs = np.zeros((n, OBS_DIM), dtype=np.float32)
        occ = {r.pos: r for r in robots}
        nxt = {r.id: (self.paths[r.id][0] if self.paths.get(r.id) else None) for r in robots}
        heading = {s: 0 for s in env.stations}
        picking = set()
        for r in robots:
            if r.station is not None and r.state == TO_STATION:
                heading[r.station] += 1
            if r.state == PICKING:
                picking.add(r.station)
        pos = np.array([r.pos for r in robots])
        gap = np.abs(pos[:, None, :] - pos[None, :, :]).sum(-1)
        near2 = (gap <= 2).sum(1) - 1
        near4 = (gap <= 4).sum(1) - 1

        for i, r in enumerate(robots):
            path = self.paths.get(r.id)
            if not path or r.state == PICKING:
                continue
            o = obs[i]
            o[0] = r.state == TO_SHELF
            o[1] = r.state == TO_STATION
            o[2] = r.state == RETURNING
            o[3] = min(r.wait, 10) / 10
            o[4] = min(len(path), 30) / 30
            b = occ.get(path[0])
            if b is not None:
                o[5] = 1
                o[6] = nxt[b.id] == r.pos                   # head-on
                o[7] = b.state == PICKING
                o[8] = nxt[b.id] is None and b.state != PICKING
                o[9] = min(b.wait, 10) / 10
                o[10] = b.carrying
                o[11] = r.station is not None and b.station == r.station
                o[12] = nxt[b.id] is not None and nxt[b.id] in occ
            prev = r.pos
            for k in range(min(LOOKAHEAD, len(path))):
                other = occ.get(path[k])
                if other is not None:
                    o[13 + k] = 1
                    o[19 + k] = nxt[other.id] == prev       # coming towards me
                prev = path[k]
            o[25] = r.carrying and r.pos in self.aisle
            o[26] = r.carrying and path[0] in self.aisle and r.pos not in self.aisle
            o[27] = near2[i] / 4
            o[28] = near4[i] / 8
            free = 0
            for dr, dc in MOVES[1:]:
                c = (r.pos[0] + dr, r.pos[1] + dc)
                if c not in occ and env.passable(r, c):
                    free += 1
            o[29] = free / 4
            behind = (2 * r.pos[0] - path[0][0], 2 * r.pos[1] - path[0][1])
            o[30] = behind in occ
            if r.state == TO_STATION:
                o[31] = r.station in picking
                o[32] = min(heading[r.station], 6) / 6
            o[33] = min(_dist(r.pos, self.goals[r.id]), 30) / 30
            o[34] = n / 48
            o[35] = r.carrying
            o[36] = min(self.since_reroute[i], 10) / 10
        return obs

    # ----------------------------------------------------------------- acting
    def act(self, options) -> List[int]:
        """Turn one option per robot into primitive moves for ``env.step``."""
        env = self.env
        actions = []
        taken = {r.pos for r in env.robots}
        for i, r in enumerate(env.robots):
            self.since_reroute[i] += 1
            path = self.paths.get(r.id)
            if not path or r.state == PICKING:
                actions.append(STAY)
                continue
            opt = int(options[i])
            self.decisions += 1
            if self.safety_after and r.wait >= self.safety_after and r.wait % 2 == 0:
                # Safety net: a robot blocked for a long time falls back to the rule
                # (reroute around its neighbours, or step aside if there is no way).
                self.safety_count += 1
                goal = self.goals[r.id]
                near = {o.pos for o in env.robots if o.id != r.id and _dist(o.pos, r.pos) <= 2}
                near.discard(goal)
                detour = astar(env, r, goal, near)
                if detour:
                    path = detour
                    self.paths[r.id] = path
                    opt = FOLLOW
                else:
                    opt = GIVE_WAY if self.rng.random() < 0.5 else WAIT
            self.option_counts[opt] += 1
            if opt in (REROUTE_NEAR, REROUTE_FAR):
                radius = 4 if opt == REROUTE_NEAR else 8
                goal = self.goals[r.id]
                near = {o.pos for o in env.robots if o.id != r.id and _dist(o.pos, r.pos) <= radius}
                near.discard(goal)
                detour = astar(env, r, goal, near)
                if detour:
                    path = detour
                    self.paths[r.id] = path
                self.since_reroute[i] = 0
                opt = FOLLOW
            if opt == WAIT:
                actions.append(STAY)
            elif opt == GIVE_WAY:
                free = [a for a in range(1, 5)
                        if (c := (r.pos[0] + MOVES[a][0], r.pos[1] + MOVES[a][1])) not in taken
                        and env.passable(r, c)]
                if free:
                    self.paths[r.id] = []
                    actions.append(self.rng.choice(free))
                else:
                    actions.append(STAY)
            else:
                step = (path[0][0] - r.pos[0], path[0][1] - r.pos[1])
                actions.append(MOVES.index(step))
        return actions


def rule_options(ctrl: HybridController, patience: int = 3) -> List[int]:
    """The rule-based behaviour written as a choice among the options."""
    out = []
    for r in ctrl.env.robots:
        if r.wait >= patience and r.wait % patience == 0:
            out.append(REROUTE_NEAR if ctrl.rng.random() < 0.7 else GIVE_WAY)
        else:
            out.append(FOLLOW)
    return out

"""Rule-based planner: A* paths with a wait-and-replan rule for conflicts.

Copyright (c) 2026 Muhammad Zeeshan Younas

Each robot follows the shortest path to its current target. When another robot
blocks the way, it waits for a few steps. If the way is still blocked, it plans
a new path that treats nearby robots as obstacles, and if there is no way
around it steps aside to give way. This is the classic decentralised scheme,
and it works well until the aisles get crowded.
"""
from __future__ import annotations

import heapq
import random
from typing import Dict, List, Optional, Set

from .env import MOVES, STAY, Cell, Robot, WarehouseEnv


def astar(env: WarehouseEnv, robot: Robot, goal: Cell,
          blocked: Optional[Set[Cell]] = None) -> Optional[List[Cell]]:
    """Shortest path from the robot to ``goal`` (start cell excluded)."""
    start = robot.pos
    if start == goal:
        return []
    blocked = blocked or set()
    def h(c: Cell) -> int:
        return abs(c[0] - goal[0]) + abs(c[1] - goal[1])
    frontier = [(h(start), 0, start)]
    came: Dict[Cell, Cell] = {}
    cost = {start: 0}
    while frontier:
        _, g, cur = heapq.heappop(frontier)
        if cur == goal:
            path = [cur]
            while path[-1] != start:
                path.append(came[path[-1]])
            path.reverse()
            return path[1:]
        if g > cost[cur]:
            continue
        for dr, dc in MOVES[1:]:
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt in blocked or not env.passable(robot, nxt):
                continue
            ng = g + 1
            if ng < cost.get(nxt, 1 << 30):
                cost[nxt] = ng
                came[nxt] = cur
                heapq.heappush(frontier, (ng + h(nxt), ng, nxt))
    return None


class RuleBasedPlanner:
    """A* with wait and replan.

    patience : (low, high) range of blocked steps before a robot replans. The
        value is drawn at random for each robot so that two robots facing each
        other do not both back away at the same moment.
    radius : robots within this Manhattan distance count as obstacles on replan.
    backoff : probability that a robot with no way around steps aside into a
        free neighbouring cell to give way.
    """

    def __init__(self, env: WarehouseEnv, patience=(1, 2), radius: int = 2, backoff: float = 0.5,
                 seed: int = 0):
        self.env = env
        self.patience = patience
        self.radius = radius
        self.rng = random.Random(seed)
        self.paths: Dict[int, List[Cell]] = {}
        self.goals: Dict[int, Optional[Cell]] = {}
        self.limit: Dict[int, int] = {}
        self.backoff = backoff
        self.replans = 0
        self.backoffs = 0

    @staticmethod
    def _shift(pos: Cell, action: int) -> Cell:
        return (pos[0] + MOVES[action][0], pos[1] + MOVES[action][1])

    def _new_limit(self, rid: int) -> None:
        self.limit[rid] = self.rng.randint(*self.patience)

    def act(self) -> List[int]:
        env = self.env
        actions = []
        for r in env.robots:
            goal = env.target(r)
            if goal is None or r.pos == goal:
                self.paths.pop(r.id, None)
                self.goals[r.id] = None
                actions.append(STAY)
                continue
            path = self.paths.get(r.id)
            if path:
                while path and path[0] == r.pos:
                    path.pop(0)
            adjacent = bool(path) and abs(path[0][0] - r.pos[0]) + abs(path[0][1] - r.pos[1]) == 1
            if self.goals.get(r.id) != goal or not adjacent:
                path = astar(env, r, goal) or []
                self.goals[r.id] = goal
                self._new_limit(r.id)
            elif r.wait >= self.limit.get(r.id, 3) and r.wait % self.limit.get(r.id, 3) == 0:
                near = {o.pos for o in env.robots if o.id != r.id and
                        abs(o.pos[0] - r.pos[0]) + abs(o.pos[1] - r.pos[1]) <= self.radius}
                near.discard(goal)
                detour = astar(env, r, goal, near)
                self._new_limit(r.id)
                if detour:
                    path = detour
                    self.replans += 1
                elif self.rng.random() < self.backoff:
                    # No way around: step aside into a free cell to give way.
                    taken = {o.pos for o in env.robots}
                    free = [a for a in range(1, 5) if env.passable(r, self._shift(r.pos, a))
                            and self._shift(r.pos, a) not in taken]
                    if free:
                        self.paths[r.id] = []
                        self.backoffs += 1
                        actions.append(self.rng.choice(free))
                        continue
            self.paths[r.id] = path
            if not path:
                actions.append(STAY)
                continue
            step = (path[0][0] - r.pos[0], path[0][1] - r.pos[1])
            actions.append(MOVES.index(step))
        return actions

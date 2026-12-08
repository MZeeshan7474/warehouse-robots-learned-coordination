"""Grid warehouse simulator with shelf-carrying robots.

Copyright (c) 2026 Muhammad Zeeshan Younas

Robots drive under a shelf, lift it, carry it to a packing station, wait while
an item is picked, return the shelf to its home cell and take the next order.

Rules
-----
* One robot per cell, and two robots can not swap cells head-on.
* An unloaded robot may drive under shelves.
* A loaded robot must stay in the aisles (it can not pass under other shelves),
  which turns the one-cell-wide aisles into the bottleneck.
* Stations are entered from above. The bottom row is an exit lane that robots
  on their way to a station may not use, so a robot that has finished picking
  can always drive out sideways.

The interface follows the Gymnasium convention loosely: ``reset(seed)`` and
``step(actions)`` with one discrete action per robot.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

Cell = Tuple[int, int]

# Cell types
FLOOR, SHELF, STATION = 0, 1, 2

# Actions: stay, up, down, left, right
MOVES: List[Cell] = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
STAY = 0

# Robot states
IDLE, TO_SHELF, TO_STATION, PICKING, RETURNING = range(5)
STATE_NAMES = ["idle", "to shelf", "to station", "picking", "returning"]


@dataclass
class Order:
    shelf: Cell
    created: int
    assigned: Optional[int] = None


@dataclass
class Robot:
    id: int
    pos: Cell
    state: int = IDLE
    shelf: Optional[Cell] = None      # home cell of the shelf this robot serves
    carrying: bool = False
    station: Optional[Cell] = None
    timer: int = 0
    wait: int = 0                     # consecutive steps blocked while wanting to move
    order: Optional[Order] = None


class WarehouseEnv:
    """Warehouse with shelf blocks, one-cell aisles and packing stations.

    Parameters
    ----------
    n_robots : number of robots.
    n_blocks : number of shelf blocks side by side (each block is 2 cells wide).
    block_len : length of each shelf block in cells.
    n_stations : number of packing stations on the bottom row.
    pick_time : steps a robot waits at the station while the item is picked.
    backlog : orders kept waiting per robot (the warehouse runs saturated, so
        throughput measures the capacity of the fleet).
    stuck_after : a robot blocked for this many consecutive steps counts as stuck.
    """

    def __init__(self, n_robots: int = 8, n_blocks: int = 9, block_len: int = 7,
                 n_stations: int = 4, pick_time: int = 4, backlog: float = 1.5,
                 stuck_after: int = 30, seed: Optional[int] = None):
        self.n_robots = n_robots
        self.n_blocks = n_blocks
        self.block_len = block_len
        self.n_stations = n_stations
        self.pick_time = pick_time
        self.backlog = backlog
        self.stuck_after = stuck_after
        self._build_layout()
        self.reset(seed)

    # ------------------------------------------------------------------ layout
    def _build_layout(self) -> None:
        L = self.block_len
        self.width = 3 * self.n_blocks + 1
        # top aisle, block, middle aisle, block, three bottom lanes (last holds stations)
        self.height = 1 + L + 1 + L + 3
        self.grid = [[FLOOR] * self.width for _ in range(self.height)]
        shelf_rows = list(range(1, 1 + L)) + list(range(2 + L, 2 + 2 * L))
        self.shelves: List[Cell] = []
        for b in range(self.n_blocks):
            for c in (3 * b + 1, 3 * b + 2):
                for r in shelf_rows:
                    self.grid[r][c] = SHELF
                    self.shelves.append((r, c))
        bottom = self.height - 1
        self.stations: List[Cell] = []
        for k in range(self.n_stations):
            c = round((k + 0.5) * self.width / self.n_stations)
            c = min(max(c, 0), self.width - 1)
            self.grid[bottom][c] = STATION
            self.stations.append((bottom, c))

    # ------------------------------------------------------------------- reset
    def reset(self, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed)
        self.t = 0
        self.delivered = 0
        self.total_wait = 0          # robot-steps spent blocked
        self.stuck_steps = 0         # robot-steps spent stuck (blocked for a long time)
        self.completion_times: List[int] = []
        self.shelf_present: Dict[Cell, bool] = {s: True for s in self.shelves}
        self.pending: List[Order] = []
        self.busy_shelves = set()
        starts = self.rng.sample(self.shelves, self.n_robots)   # park under shelves
        self.robots = [Robot(i, p) for i, p in enumerate(starts)]
        self._spawn_orders()
        self._dispatch()

    # ------------------------------------------------------------------ helpers
    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.height and 0 <= cell[1] < self.width

    def cell_type(self, cell: Cell) -> int:
        return self.grid[cell[0]][cell[1]]

    def passable(self, robot: Robot, cell: Cell) -> bool:
        """Static rule: may this robot ever stand on this cell right now?"""
        if not self.in_bounds(cell):
            return False
        kind = self.cell_type(cell)
        if kind == STATION:
            return cell == robot.station and robot.state in (TO_STATION, PICKING)
        if kind == SHELF and robot.carrying:
            return cell == robot.shelf
        if cell[0] == self.height - 1 and robot.state == TO_STATION:
            return False   # exit lane: kept clear for robots leaving a station
        return True

    def target(self, robot: Robot) -> Optional[Cell]:
        if robot.state in (TO_SHELF, RETURNING):
            return robot.shelf
        if robot.state == TO_STATION:
            return robot.station
        return None

    def occupied(self) -> Dict[Cell, int]:
        return {r.pos: r.id for r in self.robots}

    # ------------------------------------------------------------------ orders
    def _spawn_orders(self) -> None:
        want = max(1, int(round(self.backlog * self.n_robots)))
        free = [s for s in self.shelves if s not in self.busy_shelves]
        while len(self.pending) < want and free:
            s = free.pop(self.rng.randrange(len(free)))
            self.busy_shelves.add(s)
            self.pending.append(Order(s, self.t))

    def _dispatch(self) -> None:
        """Greedy nearest-free-robot assignment, shared by every control method."""
        idle = [r for r in self.robots if r.state == IDLE]
        if not idle or not self.pending:
            return
        pairs = []
        for r in idle:
            for k, o in enumerate(self.pending):
                d = abs(r.pos[0] - o.shelf[0]) + abs(r.pos[1] - o.shelf[1])
                pairs.append((d, o.created, r.id, k))
        pairs.sort()
        used_r, used_o = set(), set()
        for d, _, rid, k in pairs:
            if rid in used_r or k in used_o:
                continue
            used_r.add(rid)
            used_o.add(k)
            robot, order = self.robots[rid], self.pending[k]
            order.assigned = self.t
            robot.order, robot.shelf, robot.state, robot.wait = order, order.shelf, TO_SHELF, 0
        self.pending = [o for k, o in enumerate(self.pending) if k not in used_o]
        self._arrivals()   # a robot already under its shelf lifts it at once

    def _choose_station(self, robot: Robot) -> Cell:
        load = {s: 0 for s in self.stations}
        for r in self.robots:
            if r.station is not None and r.state in (TO_STATION, PICKING):
                load[r.station] += 1
        def cost(s: Cell) -> float:
            return abs(robot.pos[0] - s[0]) + abs(robot.pos[1] - s[1]) + 6 * load[s]
        return min(self.stations, key=cost)

    # -------------------------------------------------------------------- step
    def step(self, actions: List[int]) -> dict:
        """Advance one time step. ``actions[i]`` is the move of robot ``i``."""
        moved = self._resolve(actions)
        for r in self.robots:
            if self.target(r) is not None and r.pos != self.target(r) and not moved[r.id]:
                r.wait += 1
                self.total_wait += 1
                if r.wait >= self.stuck_after:
                    self.stuck_steps += 1
            else:
                r.wait = 0
        for r in self.robots:
            if r.state == PICKING:
                r.timer -= 1
                if r.timer <= 0:
                    self.delivered += 1
                    self.completion_times.append(self.t + 1 - r.order.assigned)
                    r.state = RETURNING
        self._arrivals()
        self.t += 1
        self._spawn_orders()
        self._dispatch()
        return self.metrics()

    def _arrivals(self) -> None:
        for r in self.robots:
            if r.state == TO_SHELF and r.pos == r.shelf:
                r.carrying = True
                self.shelf_present[r.shelf] = False
                r.station = self._choose_station(r)
                r.state = TO_STATION
            elif r.state == TO_STATION and r.pos == r.station:
                r.state = PICKING
                r.timer = self.pick_time
            elif r.state == RETURNING and r.pos == r.shelf:
                r.carrying = False
                self.shelf_present[r.shelf] = True
                self.busy_shelves.discard(r.shelf)
                r.shelf, r.station, r.order, r.state = None, None, None, IDLE

    def _resolve(self, actions: List[int]) -> List[bool]:
        """Apply the moves, cancelling any that would cause a collision."""
        n = len(self.robots)
        cur = [r.pos for r in self.robots]
        want = []
        for r, a in zip(self.robots, actions):
            if r.state == PICKING:
                a = STAY
            dr, dc = MOVES[a]
            t = (r.pos[0] + dr, r.pos[1] + dc)
            want.append(t if a != STAY and self.passable(r, t) else r.pos)
        moving = [want[i] != cur[i] for i in range(n)]
        occ = {cur[i]: i for i in range(n)}
        changed = True
        while changed:
            changed = False
            claims: Dict[Cell, List[int]] = {}
            for i in range(n):
                if moving[i]:
                    claims.setdefault(want[i], []).append(i)
            for ids in claims.values():
                if len(ids) > 1:   # two robots want the same cell: longest waiting goes
                    keep = max(ids, key=lambda i: (self.robots[i].wait, -i))
                    for i in ids:
                        if i != keep:
                            moving[i] = False
                            changed = True
            for i in range(n):
                if not moving[i]:
                    continue
                j = occ.get(want[i])
                if j is not None and j != i and (not moving[j] or want[j] == cur[i]):
                    moving[i] = False   # occupant stays, or head-on swap
                    changed = True
        for i, r in enumerate(self.robots):
            if moving[i]:
                r.pos = want[i]
        return moving

    # ----------------------------------------------------------------- metrics
    def metrics(self) -> dict:
        t = max(self.t, 1)
        ct = self.completion_times
        return {
            "step": self.t,
            "delivered": self.delivered,
            "throughput_per_1000": 1000.0 * self.delivered / t,
            "mean_completion_time": sum(ct) / len(ct) if ct else float("nan"),
            "wait_fraction": self.total_wait / (t * self.n_robots),
            "stuck_fraction": self.stuck_steps / (t * self.n_robots),
            "stuck_now": sum(1 for r in self.robots if r.wait >= self.stuck_after),
        }

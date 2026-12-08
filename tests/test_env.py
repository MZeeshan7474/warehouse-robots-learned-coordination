"""Basic safety checks for the simulator. Run with: python -m pytest tests"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warehouse import RuleBasedPlanner, WarehouseEnv
from warehouse.env import SHELF, STATION, TO_STATION


def rollout(n_robots, seed, steps=600):
    env = WarehouseEnv(n_robots=n_robots, seed=seed)
    planner = RuleBasedPlanner(env, seed=seed)
    for _ in range(steps):
        before = [r.pos for r in env.robots]
        env.step(planner.act())
        after = [r.pos for r in env.robots]
        yield env, before, after


def test_no_collisions_no_swaps_no_jumps():
    for env, before, after in rollout(24, seed=1):
        assert len(set(after)) == len(after), "two robots share a cell"
        index = {p: i for i, p in enumerate(before)}
        for i, (b, a) in enumerate(zip(before, after)):
            assert abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 1, "robot moved more than one cell"
            j = index.get(a)
            if j is not None and j != i:
                assert after[j] != b, "two robots swapped cells"


def test_loaded_robots_stay_in_aisles():
    for env, _, _ in rollout(16, seed=2):
        for r in env.robots:
            kind = env.cell_type(r.pos)
            if r.carrying and kind == SHELF:
                assert r.pos == r.shelf
            if kind == STATION:
                assert r.pos == r.station
            if r.state == TO_STATION:
                assert r.pos[0] != env.height - 1, "robot queued in the exit lane"


def test_shelves_are_conserved():
    for env, _, _ in rollout(16, seed=3):
        carried = sum(r.carrying for r in env.robots)
        assert sum(env.shelf_present.values()) + carried == len(env.shelves)


def test_orders_are_delivered_and_runs_repeat():
    def final(seed):
        env = None
        for env, _, _ in rollout(8, seed=seed, steps=500):
            pass
        return env.delivered
    assert final(0) > 50
    assert final(0) == final(0)


def test_hybrid_policy_is_safe_and_delivers():
    import pytest
    model = os.path.join(os.path.dirname(__file__), "..", "models", "hybrid_policy.npz")
    if not os.path.exists(model):
        pytest.skip("no trained model")
    from warehouse.runner import Runner
    run = Runner("hybrid", 24, seed=5, model_path=model)
    for _ in range(500):
        before = [r.pos for r in run.env.robots]
        run.step()
        after = [r.pos for r in run.env.robots]
        assert len(set(after)) == len(after)
        index = {p: i for i, p in enumerate(before)}
        for i, (b, a) in enumerate(zip(before, after)):
            j = index.get(a)
            assert j is None or j == i or after[j] != b
        for r in run.env.robots:
            if r.carrying and run.env.cell_type(r.pos) == SHELF:
                assert r.pos == r.shelf
    assert run.env.delivered > 150

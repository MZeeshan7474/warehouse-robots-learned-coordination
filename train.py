"""Train the hybrid policy with PPO (one policy shared by all robots).

    python train.py                       # default training run
    python train.py --iters 150 --workers 8

Every robot contributes its own experience to the same network. Fleet sizes
are mixed during training so that one policy works for any number of robots.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from warehouse import WarehouseEnv
from warehouse.env import PICKING, RETURNING
from warehouse.hybrid import N_OPTIONS, OBS_DIM, HybridController
from warehouse.policy import ActorCritic, Adam, log_softmax

GAMMA, LAM, CLIP, ENT, EPOCHS, BATCH = 0.99, 0.95, 0.2, 0.01, 4, 4096
R_DELIVER, R_STAGE, R_STEP, R_PROGRESS, TEAM = 1.0, 0.3, -0.02, 0.05, 0.3


def rollout(args):
    """Run one episode with the current policy and return the experience."""
    weights, n_robots, seed, steps = args
    model = ActorCritic(OBS_DIM, N_OPTIONS)
    model.set_weights(weights)
    rng = np.random.default_rng(seed)
    env = WarehouseEnv(n_robots=n_robots, seed=seed)
    ctrl = HybridController(env, seed=seed)
    O = np.zeros((steps, n_robots, OBS_DIM), np.float32)
    A = np.zeros((steps, n_robots), np.int64)
    LP = np.zeros((steps, n_robots), np.float32)
    R = np.zeros((steps, n_robots), np.float32)
    V = np.zeros((steps + 1, n_robots), np.float32)
    M = np.zeros((steps, n_robots), bool)
    ctrl.prepare()
    for t in range(steps):
        obs, active = ctrl.observe(), ctrl.active()
        act, logp = model.act(obs, rng)
        O[t], A[t], LP[t], M[t], V[t] = obs, act, logp, active, model.value(obs)
        before = [(r.state, r.carrying, ctrl.goals.get(r.id)) for r in env.robots]
        length = ctrl.path_lengths()
        env.step(ctrl.act(act))
        ctrl.prepare()
        new_length = ctrl.path_lengths()
        own = np.zeros(n_robots, np.float32)
        for i, r in enumerate(env.robots):
            state, carrying, goal = before[i]
            if state == PICKING and r.state == RETURNING:
                own[i] += R_DELIVER
            if carrying != r.carrying:
                own[i] += R_STAGE                       # lifted or returned a shelf
            if goal is not None and state != PICKING:
                own[i] += R_STEP
                if ctrl.goals.get(r.id) == goal:        # progress along the same leg
                    own[i] += R_PROGRESS * (length[i] - new_length[i])
        R[t] = (1 - TEAM) * own + TEAM * own.mean()
    V[steps] = model.value(ctrl.observe())
    adv = np.zeros_like(R)
    last = np.zeros(n_robots, np.float32)
    for t in reversed(range(steps)):
        delta = R[t] + GAMMA * V[t + 1] - V[t]
        last = delta + GAMMA * LAM * last
        adv[t] = last
    ret = adv + V[:steps]
    flat = lambda x: x.reshape(steps * n_robots, *x.shape[2:])
    return (flat(O), flat(A), flat(LP), flat(adv), flat(ret), flat(M),
            n_robots, 1000.0 * env.delivered / steps)


def update(model, opt_a, opt_c, O, A, LP, ADV, RET, M):
    adv = (ADV - ADV[M].mean()) / (ADV[M].std() + 1e-8)
    idx_all = np.arange(len(O))
    rng = np.random.default_rng(len(O))
    for _ in range(EPOCHS):
        rng.shuffle(idx_all)
        for s in range(0, len(idx_all), BATCH):
            idx = idx_all[s:s + BATCH]
            o, a, m = O[idx], A[idx], M[idx].astype(np.float32)
            k = max(m.sum(), 1.0)
            # policy
            logits, hs = model.actor.forward(o, cache=True)
            logp_all = log_softmax(logits)
            p = np.exp(logp_all)
            logp = logp_all[np.arange(len(a)), a]
            ratio = np.exp(logp - LP[idx])
            ad = adv[idx]
            clipped = ((ratio > 1 + CLIP) & (ad > 0)) | ((ratio < 1 - CLIP) & (ad < 0))
            coef = -(ad * ratio) * (~clipped) * m / k
            onehot = np.zeros_like(p)
            onehot[np.arange(len(a)), a] = 1.0
            entropy = -(p * logp_all).sum(1, keepdims=True)
            g = coef[:, None] * (onehot - p) + ENT * p * (logp_all + entropy) * (m / k)[:, None]
            opt_a.step(model.actor.backward(hs, g.astype(np.float32)))
            # value
            v, hs = model.critic.forward(o, cache=True)
            gv = ((v[:, 0] - RET[idx]) / len(idx))[:, None]
            opt_c.step(model.critic.backward(hs, gv.astype(np.float32)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--episodes", type=int, default=8, help="episodes per iteration")
    ap.add_argument("--steps", type=int, default=400, help="steps per episode")
    ap.add_argument("--robots", type=int, nargs="+", default=[8, 16, 24, 32, 48])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="models/hybrid_policy.npz")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    log_path = os.path.splitext(args.out)[0] + "_log.json"

    model = ActorCritic(OBS_DIM, N_OPTIONS, seed=args.seed)
    log = []
    if args.resume and os.path.exists(args.out):
        model = ActorCritic.load(args.out, OBS_DIM, N_OPTIONS)
        log = json.load(open(log_path)) if os.path.exists(log_path) else []
    opt_a = Adam(model.actor.params(), args.lr)
    opt_c = Adam(model.critic.params(), args.lr)
    start = len(log)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for it in range(start, start + args.iters):
            w = model.get_weights()
            jobs = [(w, args.robots[(it + e) % len(args.robots)],
                     1_000_000 + args.seed * 100_000 + it * 100 + e, args.steps)
                    for e in range(args.episodes)]
            data = pool.map(rollout, jobs)
            O, A, LP, ADV, RET, M = (np.concatenate([d[k] for d in data]) for k in range(6))
            update(model, opt_a, opt_c, O, A, LP, ADV, RET, M)
            per_robot = float(np.mean([d[7] / d[6] for d in data]))
            share = np.bincount(A[M], minlength=N_OPTIONS) / max(M.sum(), 1)
            log.append({"iter": it, "orders_per_1000_per_robot": round(per_robot, 3),
                        "option_share": [round(float(x), 4) for x in share]})
            print(f"iter {it:3d}  orders per 1000 steps per robot {per_robot:5.2f}  "
                  f"options {np.round(share, 3)}  {time.time() - t0:5.0f}s", flush=True)
            model.save(args.out)
            json.dump(log, open(log_path, "w"))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

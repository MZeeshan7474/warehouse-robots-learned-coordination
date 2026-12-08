"""Compare the rule-based planner and the learned hybrid policy.

    python evaluate.py
    python evaluate.py --robots 8 16 32 --seeds 20 --steps 3000

Both methods run in the same warehouse with the same seeds, the same
dispatcher and the same stream of random orders. Writes results/comparison.csv
(one row per run), results/comparison_summary.csv and results/comparison.png.
"""
import argparse
import csv
import os
import statistics as st

import numpy as np

from warehouse import RuleBasedPlanner, WarehouseEnv
from warehouse.hybrid import N_OPTIONS, OBS_DIM, HybridController
from warehouse.policy import ActorCritic

KEYS = ["throughput_per_1000", "throughput_per_robot", "mean_completion_time",
        "wait_fraction", "stuck_fraction", "safety_share"]
LABEL = {"rule_based": "Rule-based", "hybrid": "Learned hybrid"}
COLOR = {"rule_based": "#2f6fb7", "hybrid": "#d9622b"}
MARK = {"rule_based": "o", "hybrid": "s"}


def run(method: str, n_robots: int, seed: int, steps: int, model=None) -> dict:
    env = WarehouseEnv(n_robots=n_robots, seed=seed)
    if method == "rule_based":
        planner = RuleBasedPlanner(env, seed=seed)
        for _ in range(steps):
            env.step(planner.act())
    else:
        ctrl = HybridController(env, seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(steps):
            ctrl.prepare()
            options, _ = model.act(ctrl.observe(), rng)
            env.step(ctrl.act(options))
    m = env.metrics()
    m["safety_share"] = ctrl.safety_count / max(ctrl.decisions, 1) if method == "hybrid" else 0.0
    m["throughput_per_robot"] = m["throughput_per_1000"] / n_robots
    row = {"method": method, "robots": n_robots, "seed": seed, "steps": steps,
           "delivered": m["delivered"]}
    row.update({k: round(m[k], 4) for k in KEYS})
    return row


def plot(summary: list, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#28282a", "#6e6e6e"
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.1))
    panels = [("throughput_per_1000", "Orders delivered per 1,000 steps", 1),
              ("mean_completion_time", "Steps to complete one order", 1),
              ("wait_fraction", "Share of time robots spend blocked (%)", 100)]
    for ax, (key, label, mult) in zip(axes, panels):
        for method in ("rule_based", "hybrid"):
            rows = [s for s in summary if s["method"] == method]
            n = [s["robots"] for s in rows]
            mean = [s[key + "_mean"] * mult for s in rows]
            sd = [s[key + "_sd"] * mult for s in rows]
            ax.fill_between(n, [a - b for a, b in zip(mean, sd)], [a + b for a, b in zip(mean, sd)],
                            color=COLOR[method], alpha=0.15, linewidth=0)
            ax.plot(n, mean, color=COLOR[method], linewidth=2, marker=MARK[method], markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=LABEL[method])
        ax.set_title(label, loc="left", fontsize=10.5, color=ink)
        ax.set_xlabel("Number of robots", color=muted, fontsize=9.5)
        ax.set_xticks(n)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e6e6e2", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, labelsize=9, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c8c8c4")
    axes[0].legend(frameon=False, fontsize=9.5, loc="lower right", labelcolor=ink)
    fig.suptitle("Rule-based planner versus learned hybrid policy", x=0.012, ha="left",
                 fontsize=12, color=ink)
    fig.text(0.012, 0.01, "Lines: mean over seeds. Bands: one standard deviation.",
             color=muted, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robots", type=int, nargs="+", default=[4, 8, 12, 16, 24, 32, 48])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--model", type=str, default="models/hybrid_policy.npz")
    ap.add_argument("--out", type=str, default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model = ActorCritic.load(args.model, OBS_DIM, N_OPTIONS)

    rows, summary = [], []
    for n in args.robots:
        line = f"robots {n:3d}"
        means = {}
        for method in ("rule_based", "hybrid"):
            runs = [run(method, n, seed, args.steps, model) for seed in range(args.seeds)]
            rows += runs
            s = {"method": method, "robots": n, "seeds": args.seeds, "steps": args.steps}
            for key in KEYS:
                vals = [r[key] for r in runs]
                s[key + "_mean"] = round(st.mean(vals), 4)
                s[key + "_sd"] = round(st.stdev(vals), 4) if len(vals) > 1 else 0.0
            summary.append(s)
            means[method] = s
            line += (f"   {LABEL[method]}: {s['throughput_per_1000_mean']:6.1f} "
                     f"(blocked {100 * s['wait_fraction_mean']:4.1f}%)")
        gain = 100 * (means["hybrid"]["throughput_per_1000_mean"] /
                      means["rule_based"]["throughput_per_1000_mean"] - 1)
        print(line + f"   change {gain:+.1f}%", flush=True)

    with open(os.path.join(args.out, "comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "comparison_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    plot(summary, os.path.join(args.out, "comparison.png"))
    print(f"wrote {args.out}/comparison.csv, comparison_summary.csv, comparison.png")


if __name__ == "__main__":
    main()

"""Sweep the number of robots and record how the rule-based planner scales.

    python run_experiments.py
    python run_experiments.py --robots 4 8 16 32 --seeds 10 --steps 3000

Writes results/rule_based.csv (one row per run), results/rule_based_summary.csv
(mean and standard deviation per fleet size) and results/throughput_vs_robots.png.
"""
import argparse
import csv
import os
import statistics as st

from warehouse import RuleBasedPlanner, WarehouseEnv

FIELDS = ["method", "robots", "seed", "steps", "delivered", "throughput_per_1000",
          "throughput_per_robot", "mean_completion_time", "wait_fraction", "stuck_fraction"]


def run(n_robots: int, seed: int, steps: int) -> dict:
    env = WarehouseEnv(n_robots=n_robots, seed=seed)
    planner = RuleBasedPlanner(env, seed=seed)
    for _ in range(steps):
        env.step(planner.act())
    m = env.metrics()
    return {
        "method": "rule_based", "robots": n_robots, "seed": seed, "steps": steps,
        "delivered": m["delivered"],
        "throughput_per_1000": round(m["throughput_per_1000"], 2),
        "throughput_per_robot": round(m["throughput_per_1000"] / n_robots, 2),
        "mean_completion_time": round(m["mean_completion_time"], 2),
        "wait_fraction": round(m["wait_fraction"], 4),
        "stuck_fraction": round(m["stuck_fraction"], 4),
    }


def plot(summary: list, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, blue = "#28282a", "#6e6e6e", "#2f6fb7"
    n = [s["robots"] for s in summary]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    panels = [("throughput_per_1000", "Orders delivered per 1,000 steps", False),
              ("throughput_per_robot", "Orders per 1,000 steps, per robot", False),
              ("wait_fraction", "Share of time robots spend blocked", True)]
    for ax, (key, label, pct) in zip(axes, panels):
        mean = [s[key + "_mean"] * (100 if pct else 1) for s in summary]
        sd = [s[key + "_sd"] * (100 if pct else 1) for s in summary]
        ax.fill_between(n, [a - b for a, b in zip(mean, sd)], [a + b for a, b in zip(mean, sd)],
                        color=blue, alpha=0.15, linewidth=0)
        ax.plot(n, mean, color=blue, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5)
        if key == "throughput_per_1000":   # what perfect scaling from the smallest fleet would give
            ideal = [mean[0] * k / n[0] for k in n]
            ax.plot(n, ideal, color=muted, linewidth=1.2, linestyle=(0, (4, 3)))
            k = len(n) - 2
            ax.annotate("no congestion", (n[k], ideal[k]), xytext=(10, -4),
                        textcoords="offset points", ha="left", va="top", color=muted, fontsize=9)
            ax.annotate("rule-based", (n[-1], mean[-1]), xytext=(-6, -10),
                        textcoords="offset points", ha="right", va="top", color=ink, fontsize=9)
        ax.set_title(label + (" (%)" if pct else ""), loc="left", fontsize=10.5, color=ink)
        ax.set_xlabel("Number of robots", color=muted, fontsize=9.5)
        ax.set_xticks(n)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e6e6e2", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, labelsize=9, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c8c8c4")
    fig.suptitle("Rule-based planner (A* with wait and replan): scaling with fleet size",
                 x=0.012, ha="left", fontsize=12, color=ink)
    fig.text(0.012, 0.01, "Line: mean over seeds. Band: one standard deviation.",
             color=muted, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robots", type=int, nargs="+", default=[4, 8, 12, 16, 24, 32, 48])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--out", type=str, default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, summary = [], []
    for n in args.robots:
        runs = [run(n, seed, args.steps) for seed in range(args.seeds)]
        rows += runs
        s = {"method": "rule_based", "robots": n, "seeds": args.seeds, "steps": args.steps}
        for key in FIELDS[5:]:
            vals = [r[key] for r in runs]
            s[key + "_mean"] = round(st.mean(vals), 4)
            s[key + "_sd"] = round(st.stdev(vals), 4) if len(vals) > 1 else 0.0
        summary.append(s)
        print(f"robots {n:3d}  per 1000 steps {s['throughput_per_1000_mean']:6.1f} "
              f"(sd {s['throughput_per_1000_sd']:.1f})  per robot {s['throughput_per_robot_mean']:5.1f}  "
              f"blocked {100 * s['wait_fraction_mean']:4.1f}%  stuck {100 * s['stuck_fraction_mean']:.2f}%")

    with open(os.path.join(args.out, "rule_based.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "rule_based_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    plot(summary, os.path.join(args.out, "throughput_vs_robots.png"))
    print(f"wrote {args.out}/rule_based.csv, rule_based_summary.csv, throughput_vs_robots.png")


if __name__ == "__main__":
    main()

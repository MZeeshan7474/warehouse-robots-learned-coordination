"""Draw the extra figures for the README from saved results.

    python make_plots.py

Reads results/comparison.csv and models/hybrid_policy_log.json, runs a short
analysis of what the policy does in each situation, and writes:

    results/gain.png               throughput gain of the learned policy
    results/training.png           learning curve and option use during training
    results/policy_behaviour.png   which option the policy picks in each situation
    results/policy_behaviour.csv   the numbers behind that figure
"""
import csv
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from warehouse.hybrid import N_OPTIONS, OBS_DIM, OPTION_NAMES
from warehouse.runner import Runner

INK, MUTED, GRID = "#28282a", "#6e6e6e", "#e6e6e2"
BLUE, ORANGE = "#2f6fb7", "#d9622b"
OPTION_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def style(ax, title, xlabel=None):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c8c8c4")


def plot_gain(out):
    rows = list(csv.DictReader(open(os.path.join(out, "comparison.csv"))))
    value = {(r["method"], int(r["robots"]), int(r["seed"])): float(r["throughput_per_1000"]) for r in rows}
    fleets = sorted({int(r["robots"]) for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    mean, sd, wins = [], [], []
    for n in fleets:
        gains = [100 * (value[("hybrid", n, s)] / value[("rule_based", n, s)] - 1) for s in seeds]
        mean.append(st.mean(gains))
        sd.append(st.stdev(gains))
        wins.append(sum(g > 0 for g in gains))
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(fleets))
    ax.bar(x, mean, width=0.55, color=ORANGE)
    ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for xi, m, s in zip(x, mean, sd):
        ax.text(xi, m + s + 1.2, f"+{m:.0f}%", ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(x, [f"{n}\n({w}/{len(seeds)})" for n, w in zip(fleets, wins)])
    ax.set_ylim(0, max(m + s for m, s in zip(mean, sd)) + 7)
    style(ax, "Throughput gain of the learned policy over the rule-based planner (%)", "Number of robots")
    fig.text(0.012, 0.012, f"Bars: mean gain over {len(seeds)} paired seeds. Whiskers: one standard deviation. "
             "In brackets: seeds on which the learned policy won.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(out, "gain.png"), dpi=160)
    plt.close(fig)
    return dict(zip(fleets, zip(mean, sd, wins)))


def plot_training(out, log_path="models/hybrid_policy_log.json"):
    log = json.load(open(log_path))
    it = np.array([e["iter"] for e in log])
    y = np.array([e["orders_per_1000_per_robot"] for e in log])
    share = np.array([e["option_share"] for e in log]) * 100
    k = 10
    smooth = lambda v: np.convolve(v, np.ones(k) / k, mode="valid")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    ax.plot(it, y, color=ORANGE, linewidth=1, alpha=0.3)
    ax.plot(it[k - 1:], smooth(y), color=ORANGE, linewidth=2)
    ax.set_ylim(bottom=0)
    style(ax, "Orders per 1,000 steps, per robot, during training", "Training iteration")
    ax = axes[1]
    for j in range(1, N_OPTIONS):
        s = smooth(share[:, j])
        ax.plot(it[k - 1:], s, color=OPTION_COLORS[j], linewidth=2, label=OPTION_NAMES[j].capitalize())
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, ncol=2, loc="upper right")
    style(ax, "How often each option is chosen (% of decisions)", "Training iteration")
    fig.text(0.012, 0.012, f"Thick lines: moving average over {k} iterations. Fleet sizes of 8 to 48 robots are mixed. "
             "The remaining share of decisions is 'follow'.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(out, "training.png"), dpi=160)
    plt.close(fig)


def analyse_policy(n_robots=24, seeds=(0, 1, 2), steps=1000):
    """Record the observation and the chosen option for every decision."""
    O, A = [], []
    for seed in seeds:
        run = Runner("hybrid", n_robots, seed)
        for _ in range(steps):
            run.ctrl.prepare()
            obs, active = run.ctrl.observe(), run.ctrl.active()
            options, _ = run.model.act(obs, run.rng)
            O.append(obs[active])
            A.append(options[active])
            run.env.step(run.ctrl.act(options))
    O, A = np.concatenate(O), np.concatenate(A)
    blocked, oncoming = O[:, 5] == 1, O[:, 19:25].sum(1) > 0
    situations = [
        ("Path clear", ~blocked & ~oncoming),
        ("Path clear, robot ahead\ncoming towards me", ~blocked & oncoming),
        ("Blocked head-on", blocked & (O[:, 6] == 1)),
        ("Blocked behind a robot\npicking at the station", blocked & (O[:, 7] == 1)),
        ("Blocked in a station queue", blocked & (O[:, 11] == 1) & (O[:, 7] == 0) & (O[:, 6] == 0)),
    ]
    table = []
    for name, mask in situations:
        counts = np.bincount(A[mask], minlength=N_OPTIONS)
        table.append((name, int(mask.sum()), 100 * counts / max(mask.sum(), 1)))
    return table


def plot_behaviour(out):
    table = analyse_policy()
    with open(os.path.join(out, "policy_behaviour.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["situation", "decisions"] + [f"{n} (%)" for n in OPTION_NAMES])
        for name, count, pct in table:
            w.writerow([name.replace("\n", " "), count] + [round(float(p), 1) for p in pct])
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    y = np.arange(len(table))[::-1]
    left = np.zeros(len(table))
    for j in range(N_OPTIONS):
        vals = np.array([pct[j] for _, _, pct in table])
        ax.barh(y, vals, left=left, height=0.58, color=OPTION_COLORS[j], edgecolor="white",
                linewidth=2, label=OPTION_NAMES[j].capitalize())
        for yi, v, l in zip(y, vals, left):
            if v >= 7:
                ax.text(l + v / 2, yi, f"{v:.0f}", ha="center", va="center", fontsize=9, color=INK)
        left += vals
    ax.set_yticks(y, [name for name, _, _ in table])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, ncol=5, loc="lower left",
              bbox_to_anchor=(0, 1.0), handlelength=1, columnspacing=1.4)
    ax.set_xlabel("Share of decisions (%)", color=MUTED, fontsize=9.5)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.tick_params(axis="y", labelcolor=INK)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    fig.suptitle("What the learned policy does in each situation", x=0.012, ha="left", fontsize=12, color=INK)
    fig.text(0.012, 0.012, "24 robots, 3 seeds, 1,000 steps each.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(os.path.join(out, "policy_behaviour.png"), dpi=160)
    plt.close(fig)
    return table


def main() -> None:
    out = "results"
    gains = plot_gain(out)
    for n, (m, s, w) in gains.items():
        print(f"robots {n:3d}  gain {m:+5.1f}% (sd {s:.1f})  seeds won {w}")
    plot_training(out)
    for name, count, pct in plot_behaviour(out):
        print(f"{name.replace(chr(10), ' '):48s} {count:6d}  {np.round(pct, 0)}")
    print("wrote results/gain.png, training.png, policy_behaviour.png, policy_behaviour.csv")


if __name__ == "__main__":
    main()

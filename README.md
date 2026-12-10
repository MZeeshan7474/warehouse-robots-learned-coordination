# Warehouse Robots: Rule-Based Planning versus Learned Coordination

A grid warehouse simulation in which a fleet of robots carries shelves to packing stations. The project compares a rule-based planner with a learned multi-agent policy on how well each one handles congestion in narrow aisles.

![Rule-based planner and learned hybrid policy with 32 robots](media/compare_32.gif)

## Main result

Both methods run in the same warehouse, with the same dispatcher and the same random seeds (20 seeds per fleet size, 2,000 steps per run).

| Robots | Rule-based (orders per 1,000 steps) | Learned hybrid | Change | Steps per order, rule-based | Steps per order, learned |
|-------:|-----------:|-----------:|-------:|-----------:|-----------:|
| 4 | 101 | 105 | +4% | 24.9 | 24.1 |
| 8 | 186 | 206 | +11% | 26.0 | 23.8 |
| 12 | 261 | 299 | +14% | 27.2 | 24.1 |
| 16 | 317 | 382 | +20% | 29.4 | 24.9 |
| 24 | 414 | 528 | +27% | 33.5 | 26.9 |
| 32 | 488 | 643 | +32% | 38.2 | 29.4 |
| 48 | 567 | 749 | +32% | 50.8 | 38.5 |

![Comparison chart](results/comparison.png)

The learned policy delivers more orders at every fleet size. The gain is small when the floor is quiet (4 robots) and grows to about 32 percent when it is crowded (32 and 48 robots).

![Throughput gain](results/gain.png)

With 8 robots or more, the learned policy won on all 20 seeds. With 4 robots it won on 17 of 20, which is expected because there is almost no congestion to fix.

## The problem

Each robot drives under a shelf, lifts it, carries it to a packing station, waits while an item is picked, returns the shelf to its home cell and takes the next order. The rules that make this hard are:

- One robot per cell, and two robots cannot swap cells head-on.
- An unloaded robot may drive under shelves, but a loaded robot must stay in the aisles.
- The aisles between shelf blocks are one cell wide, so two loaded robots cannot pass each other.
- Stations are entered from above. The bottom row is an exit lane that stays clear for robots leaving a station.

The default warehouse is 28 by 19 cells with 252 shelves and 4 packing stations. Orders are generated so that there is always work waiting, which means the throughput measures the capacity of the fleet.

## Method 1: rule-based planner

`warehouse/planner.py` is a decentralised scheme:

1. Orders go to the nearest free robot (this dispatcher lives in the simulator, so both methods share it).
2. Each robot follows the shortest A* [1] path to its target.
3. A blocked robot waits for one or two steps, then replans around the robots next to it.
4. If there is no way around, it steps aside into a free cell to give way.

The waiting time, the replanning radius and the give-way probability were tuned on separate seeds before the comparison, so the learned policy is measured against the best version of this planner that I found, not against a weak one.

## Method 2: learned hybrid policy

`warehouse/hybrid.py` keeps the same A* routes and replaces the fixed rules with a small neural network. At every step the network picks one option for each robot:

| Option | Meaning |
|---|---|
| Follow | take the next step of the current path |
| Wait | hold position |
| Reroute near | replan around robots within 4 cells |
| Reroute far | replan around robots within 8 cells |
| Give way | step aside into a free neighbouring cell |

Each robot sees only its own surroundings (37 numbers): its task, how long it has been blocked, what is on the next six cells of its path and whether those robots are coming towards it, whether it is about to enter a one-cell aisle, and how busy its station is.

One network is shared by all robots and trained with PPO [2] (`train.py`). Training mixes fleet sizes of 8, 16, 24, 32 and 48, so the same policy works for any number of robots. The network, backpropagation and the Adam optimiser [3] are written in plain NumPy (`warehouse/policy.py`), so the project needs no deep learning library. Training takes about five minutes on a two-core CPU.

### Training

![Training curve](results/training.png)

Most of the improvement comes in the first 30 iterations. Early in training the policy tries every option often. It then keeps "reroute near" and "give way" and almost stops using "wait" and "reroute far".

### What the policy learned

![Policy behaviour](results/policy_behaviour.png)

Measured over 3,000 steps with 24 robots:

- When the path ahead is clear, it follows the path 90 percent of the time.
- When a robot further along the path is coming towards it, it reroutes 28 percent of the time, before the two meet. The rule-based planner only reacts after it is already blocked.
- In a head-on block, it reroutes or gives way about 40 percent of the time.
- Behind a robot that is picking at a station, it holds its place in the queue 92 percent of the time and rarely reroutes.

### Safety net

The policy sees only a few cells around each robot, so in rare cases a robot at the end of a jam cannot tell that it is in one. A robot blocked for 10 steps therefore falls back to the rule (reroute, or step aside). This fallback handles 0.5 percent of decisions with 48 robots and about 0.1 percent or less with 32 or fewer. In an earlier test without it (10 seeds), 3 of the 20 runs with 32 and 48 robots lost a clear part of their throughput to a long jam.

## Notes on the comparison

- The policy was trained on seeds that are different from the 20 evaluation seeds. Fleet sizes of 4 and 12 were never used in training.
- Training and evaluation use the same warehouse layout. How the policy transfers to other layouts has not been tested yet.
- With 48 robots the learned policy spends more time blocked than the rule-based planner (33 against 28 percent) while delivering more. Its robots reach the stations sooner and then wait in the station queues, which are close to their limit of about 800 orders per 1,000 steps.
- Random orders come from the same seed for both methods, but the exact order sequence differs once the two fleets behave differently.

## How to run

On Windows, double-click `setup_env.bat` once. It creates a private environment in the `.venv` folder and installs the packages there, so your main Python setup is not changed. Then double-click `run_demo.bat` to watch both methods side by side.

To run the other scripts, open a terminal in the project folder and activate the environment first:

```
.venv\Scripts\activate

python run_demo.py --method compare --robots 32 --live        # live window, both methods
python run_demo.py --method compare --robots 32 --mp4 media/compare_32.mp4
python evaluate.py --seeds 20                                 # comparison tables and chart
python make_plots.py                                          # gain, training and behaviour figures
python train.py --iters 150                                   # retrain the policy
python run_experiments.py                                     # rule-based scaling study
python -m pytest tests                                        # safety checks
```

The live window uses tkinter, which comes with Python. MP4 export needs ffmpeg on the PATH.

## Project layout

```
warehouse/env.py        simulator: layout, robots, orders, collision rules, metrics
warehouse/planner.py    A* and the rule-based planner
warehouse/hybrid.py     options, local observations and the safety net
warehouse/policy.py     NumPy actor-critic network and Adam
warehouse/runner.py     runs either method through one interface
warehouse/render.py     drawing, GIF and MP4 export
train.py                PPO training
evaluate.py             comparison of both methods
make_plots.py           extra figures for this README
run_demo.py             live window, GIF or MP4
run_experiments.py      rule-based scaling study
models/                 trained policy and training log
results/                CSV files and charts
media/                  demo GIF and videos
tests/                  collision, shelf and repeatability checks
```

## Next steps

1. Stress scenarios: a rush of orders in one zone and a broken-down robot in an aisle.
2. Other layouts, to test how well the policy transfers.
3. A pure learned policy without A* routes, as a third method.

## References

[1] P. E. Hart, N. J. Nilsson and B. Raphael, "A Formal Basis for the Heuristic Determination of Minimum Cost Paths," IEEE Transactions on Systems Science and Cybernetics, vol. 4, no. 2, pp. 100-107, 1968. https://doi.org/10.1109/TSSC.1968.300136

[2] J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017. https://arxiv.org/abs/1707.06347

[3] D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," International Conference on Learning Representations (ICLR), 2015. https://arxiv.org/abs/1412.6980

## How to cite

If you use this code or build on this work, in a paper or anywhere else, please cite it:

```bibtex
@software{younas2026warehouserobots,
  author  = {Younas, Muhammad Zeeshan},
  title   = {Warehouse Robots: Rule-Based Planning versus Learned Coordination},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/MZeeshan7474/warehouse-robots-learned-coordination}
}
```

GitHub also shows a "Cite this repository" button on this page, generated from `CITATION.cff`.

## License

Copyright (c) 2026 Muhammad Zeeshan Younas. Released under the [MIT License](LICENSE). You may use, modify, and redistribute this code provided the copyright notice is kept. If you use this work, please cite it.

## Author

Muhammad Zeeshan Younas, Southern Methodist University

Copyright (c) 2026 Muhammad Zeeshan Younas

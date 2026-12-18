# A mini-AlphaZero for 6x6 Othello

Final project for CSCI 4511W at the University of Minnesota. Single author: Anant Gupta.

## What this is

A small convolutional network with a value head and a policy head guides Monte Carlo tree search on 6x6 Othello. The network is trained by self-play in PyTorch with mini-batch stochastic gradient descent with momentum. The learned player is compared in a round robin against hand-crafted players: a random player, a greedy one-ply player, plain Monte Carlo tree search with random playouts, and depth-limited alpha-beta search with three evaluation functions (disc difference, square weights, and mobility with corners). Two further experiments use the same search with parts of the learned player removed or swapped (value head only, policy head only, and a leaf value taken from another source).

Every player gets the same time per move. Every number in the report is produced from the CSV files in `results/` by `experiments/make_tables.py` and `experiments/plots.py`.

## Setup

The project targets Python 3.12.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The code uses a CUDA device when one is available and the CPU otherwise, and it logs which one it used. Self-play always runs on the CPU, in worker processes when `--workers` is above 1.

## Running the tests

Run everything from this folder.

```
python -m pytest -q
```

The tests cover the board, the evaluations, the baselines, the search, the network, the self-play, the training code and its liveness check, the statistics, the match harness, the table and figure scripts, and the chain driver.

## Reproducing the results

All commands run from this folder. The constants live in `config.py`, and each run writes `run_info.json` with the commit, the library versions, the device and the constants.

1. Optimizer, regularization, search constants. These steps write `results/tuning.csv`. They start from the network saved at iteration 4 of a short pilot run named `pilot` (`runs/pilot/it_4.pt`), which is not tracked. The four log rows of that pilot, 10 self-play games each, are in `results/training_log.csv`.

```
python -m learning.tune grid2 --retune
python -m learning.tune runner_up --retune
python -m learning.tune veto --retune
python -m learning.tune lambda --retune
python -m learning.tune pilots --retune
```

2. Training. Two runs with different seeds, named `v2` and `v2_seed2`. Training stops early with an error if the network gives nearly the same output for every position in two iterations in a row. A run also stops before an iteration that would pass the time budget.

```
python -m learning.train v2 --seed 4511 --log results\training_log.csv --info results\run_info.json --budget-hours 3.25 --workers 8
python -m learning.train v2_seed2 --seed 104511 --log runs\v2_seed2\training_log.csv --info runs\v2_seed2\run_info.json --budget-hours 3.25 --workers 8
```

3. Timing. The simulations per second of the search on each device, measured with an untrained network. This writes `results/timing.csv`, which the timing table reads.

```
python -c "from learning.puct import measure_timing; measure_timing()"
```

4. Matches, statistics, tables and figures. The driver waits for both runs, checks the final checkpoint (a score against the random player and the liveness check), plays the games that are missing from `results/games.csv`, fits the ratings, and writes the tables to `report/tables/` and the figures to `report/figures/`. It saves its state in `runs/status.json` and can be started again after an interruption.

```
python -m experiments.run_all --train-run v2 --seed2-run v2_seed2
```

`results/games.csv` starts with the games among the hand-crafted players, which do not depend on training. `results/run1/` holds the files of an earlier training run, kept for the record.

## Layout

```
config.py            constants and file locations
othello/
  board.py           rules, state and the aima Game subclass
agents/
  evaluations.py     three evaluation functions
  baselines.py       random, greedy and alpha-beta players
  mcts.py            plain Monte Carlo tree search
learning/
  network.py         input planes and the network
  puct.py            search guided by the network
  selfplay.py        self-play games, single process and worker pool
  train.py           training loop, liveness check, checkpoints
  tune.py            grid search and pilot runs
experiments/
  matches.py         match harness and openings
  runners.py         round robin, ablations and cross-inference blocks
  stats.py           scores, intervals and ratings
  run_all.py         the chain driver
  make_tables.py     LaTeX tables from the CSV files
  plots.py           figures from the CSV files
tests/               pytest files, grouped by package
  othello/ agents/ learning/ experiments/
  support/           shared test helpers and a second Othello implementation for checks
results/             CSV files and run_info.json (run1/ holds an earlier run)
models/              saved weights
runs/                checkpoints and driver state during training (not tracked)
report/              LaTeX source, bibliography, generated tables and figures
```

## Sources Used

Course material:

- Lecture 11, slides 9 to 13 and 27 to 36 (game functions, minimax, alpha-beta, evaluation functions, cutoff).
- Lecture 12, slides 5, 8 to 13, 15 to 20 and 35 to 38 (normalized evaluation, quiescence, the four Monte Carlo tree search steps, UCB1, pseudocode, caveats).
- Lecture 13, slide 12, and Lecture 14, slides 14 and 15 (evaluation as a linear function of the win chance, equal time per move).
- Discussions 2, 3, 7, 8, 10 and 11 (Monte Carlo tree search and UCB1 checks, evaluation design, results-table layout, citations).
- Russell and Norvig, Artificial Intelligence: A Modern Approach: Chapter 5 (alpha-beta search, move ordering, evaluation functions, Monte Carlo tree search, p.356 on mobility in Othello), Chapter 19 (training, validation and test sets pp.1208 and 1230 to 1231, grid search p.1241, learning rate p.1253, mini-batch gradient descent pp.1255 to 1256, L2 regularization pp.1258 to 1259), Chapter 21 (convolutional networks pp.1397 to 1405, residual networks p.1405, learning rate and momentum pp.1407 to 1408, batch normalization p.1411).
- aima-python, `aima/games.py` at commit f104e03: the `Game` base class and the search patterns.

Papers and outside facts:

- Silver et al., "Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm" (arXiv:1712.01815): value and policy heads, the loss, root noise, move sampling in self-play.
- Boige, Boumaza and Scherrer, "The Surprising Effectiveness of Approximate Value Iteration in Self-Play" (arXiv:2609.09094): the policy-guided search formula and the idea of swapping only the leaf value in the cross-inference test.
- Feinstein (1993), as published on the Nottingham page "Perfect play in 6x6 Othello from two alternative starting positions": the solved game used in the engine's regression test.
- World Othello Federation rules: the rules of play, including forfeited turns and the end of the game.

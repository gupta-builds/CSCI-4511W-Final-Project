# A mini-AlphaZero for 6x6 Othello

Final project for CSCI 4511W at the University of Minnesota. Single author: Anant Gupta.

## What this is

A small convolutional network with a value head and a policy head guides a Monte Carlo tree search (PUCT) on 6x6 Othello, and the network is trained from scratch by self-play in PyTorch with mini-batch stochastic gradient descent with momentum. The learned player is compared, at an equal time per move, with hand-crafted players: a random player, a greedy one-ply player, plain Monte Carlo tree search with random playouts, and depth-limited alpha-beta search with three evaluation functions (disc difference, square weights, and mobility with corners).

Two further experiments use the same search with parts of the learned player removed or swapped: value head only, policy head only, and a leaf value taken from another source. The LaTeX tables and figures of the report are generated from the CSV files in `results/` by `experiments/make_tables.py` and `experiments/plots.py`, and they are in `report/tables/` and `report/figures/`.

## Setup

The project targets Python 3.12 (the results were produced with Python 3.12.14 and torch 2.14.1). Git must be on the path, because `aima` is installed from GitHub at a fixed commit.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`. The code uses a CUDA device when one is available and the CPU otherwise, and it logs which one it used. For a CUDA build of torch, add `--extra-index-url https://download.pytorch.org/whl/cu130` to the `pip install` command (the comment in `requirements.txt` says the same). Without it, pip installs the build from PyPI. Self-play always runs on the CPU, in worker processes when `--workers` is above 1.

## Running the tests

Run everything from this folder.

```
python -m pytest -q
```

The suite has 166 tests and takes about 5 minutes. It covers the board, the evaluations, the baselines, the search, the network, the self-play, the training code and its liveness check, the statistics, the match harness, the table and figure scripts, the report source files, and the chain driver. Three tests in `tests/experiments/test_report_tools.py` read `report/main.tex` and `report/citations.bib`.

## Reproducing the results

All commands run from this folder, with forward slashes in paths so they work on every system. The constants live in `config.py`. Each training run writes a `run_info.json` with the commit, the library versions, the device and the constants. Times below were measured on one machine with a 24-thread CPU and one CUDA GPU.

1. Optimizer, regularization and search constants (under 1 hour). These steps append rows to `results/tuning.csv`. They start from `runs/pilot/it_4.pt`, which is not tracked and is not created by a command in this repository (see "A known gap" below).

```
python -m learning.tune grid2 --retune
python -m learning.tune runner_up --retune
python -m learning.tune veto --retune
python -m learning.tune lambda --retune
python -m learning.tune pilots --retune
```

2. Training (about 3.2 hours per run). Two runs with different seeds, named `v2` and `v2_seed2`, were run at the same time with 8 self-play workers each. A run stops with an error if the network gives nearly the same output for every position in two iterations in a row, and it stops before an iteration that would pass the time budget. The budget ended both runs after iteration 20 of 25. The checkpoints go to `runs/<run>/it_<k>.pt`, and the weights of iteration 20 of `v2` were copied to `models/final.pt` by hand.

```
python -m learning.train v2 --seed 4511 --log results/training_log.csv --info results/run_info.json --budget-hours 3.25 --workers 8
python -m learning.train v2_seed2 --seed 104511 --log runs/v2_seed2/training_log.csv --info runs/v2_seed2/run_info.json --budget-hours 3.25 --workers 8
```

3. Timing (under 1 minute). The simulations per second of the search on each device, measured with an untrained network. This writes `results/timing.csv`, which the timing table reads.

```
python -c "from learning.puct import measure_timing; measure_timing()"
```

4. Matches, statistics, tables and figures. The driver waits for both runs, checks the final checkpoint (a score against the random player and the liveness check), plays the games that are missing from `results/games.csv`, fits the ratings into `results/elo.csv`, and writes the tables and figures. It saves its state in `runs/status.json` and can be started again after an interruption. The 3,000 games among the hand-crafted players take up to about 3 hours if `results/games.csv` is empty. The 1,200 round-robin games of the learned player take about 1 hour, the 800 ablation games about 50 minutes and the 400 cross-inference games about 25 minutes.

```
python -m experiments.run_all --train-run v2 --seed2-run v2_seed2 --hard-stop 2099-01-01T00:00:00 --train-hard-stop 2099-01-01T00:00:00
```

The two stop times default to the evening of 2026-12-18, so a later run has to pass them as above, or it plays no games. A single block can also be played alone with `python -m experiments.runners {round_robin,ablations,cross_inference}`, which takes `--out`, `--checkpoint`, `--seed2-checkpoint`, `--strongest`, `--budget` and `--smoke`.

5. Tables and figures only (a few seconds). This reads the committed CSV files and rewrites `report/tables/*.tex` and `report/figures/*.pdf`. Nothing is played or trained.

```
python -m experiments.make_tables
python -m experiments.plots
```

## Where the outputs go

| Output | Written by | Location |
| --- | --- | --- |
| Games, one row per game | `experiments.run_all`, `experiments.runners` | `results/games.csv` |
| The 100 openings | the round robin | `results/openings.csv` |
| Elo ratings with bootstrap intervals | `experiments.run_all` | `results/elo.csv` |
| Training log of every run | `learning.train` | `results/training_log.csv` (runs `pilot`, `final` and `v2`) |
| Tuning and pilot trials | `learning.tune` | `results/tuning.csv` |
| Simulations per second | `learning.puct.measure_timing` | `results/timing.csv` |
| Commit, versions, device, constants | `learning.train` | `results/run_info.json` |
| Final weights (a copy of `runs/v2/it_20.pt`) | copied by hand | `models/final.pt` |
| LaTeX tables | `experiments.make_tables` | `report/tables/` |
| Figures | `experiments.plots` | `report/figures/` |
| Checkpoints, driver state, datasets | all of the above | `runs/` (not tracked) |

Each row of `results/games.csv` holds the pairing (such as `ab_disc_vs_learned`), the opening id, the two agents, the winner (an agent name or `draw`), the disc counts, the placements, the forfeits, the mean and maximum move time, the mean simulations per move, the mean search depth, the number of overruns, the mean move time of each color, the device and the seed. The variants are named `value_only`, `policy_only`, `cross_e3` and `cross_seed2`.

## The first run

`results/run1/` holds the files of an earlier complete run of the whole chain, kept for the record. The network of that run gave the same output for every position, because the learning rate had been chosen on data from an untrained network. The games that involve the learned agent were therefore played again with the repaired settings (the liveness check in training, tuning and the pilots), and that second run is the one in `results/`. The 3,000 games among the hand-crafted players do not depend on training and are the same in both runs. The first rows of `results/tuning.csv` (142 rows) and the `final` rows of `results/training_log.csv` come from the first run, and the files in `results/run1/` contain them as well. `results/run1/games_learned_run1.csv` holds the 2,400 games of the first run that involve the learned agent or one of its variants, and `results/run1/games.csv` holds all 5,400 of its games.

## A known gap

`runs/pilot/it_4.pt` is the network after the fourth iteration of a short pilot run (4 iterations of 10 self-play games, whose four rows are the `pilot` rows of `results/training_log.csv`). It was made by an earlier pilot run, and no command in this repository recreates it. It is used in two places: its self-play games build the dataset on which the optimizer settings are compared (`runs/tune_dataset2.pt`), and the veto runs continue training from it. The rows of `results/tuning.csv` record the outcome of those steps, so the reported settings can be checked without running them again.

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
  puct.py            search guided by the network, and the timing measurement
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
tests/
  othello/           test_board.py
  agents/            test_evaluations.py, test_baselines.py, test_mcts.py
  learning/          test_network.py, test_puct.py, test_selfplay.py, test_train.py, test_tune.py
  experiments/       test_stats.py, test_matches.py, test_runners.py, test_run_all.py, test_report_tools.py
  support/           shared test helpers and a second Othello implementation for checks
results/             CSV files and run_info.json (run1/ holds the first run)
models/              final.pt, the weights used in the matches
runs/                checkpoints and driver state (not tracked)
report/              LaTeX source, bibliography, generated tables and figures
requirements.txt     pinned packages
pytest.ini           test settings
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

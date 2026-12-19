# A mini-AlphaZero for 6x6 Othello

Anant Gupta completed this project for CSCI 4511W at the University of Minnesota.

## What this is

A compact neural network with both value and policy outputs is used to inform a Monte Carlo tree search algorithm (called PUCT) for playing 6×6 Othello. The network (43,662 parameters) is trained using self-play and mini-batch stochastic gradient descent with momentum, within PyTorch. The resulting automated player is then pitted against four manually defined players — a random player, a greedy 1-ply player, plain Monte-Carlo tree search with random game continuation, and a depth-limited alpha-beta search with three different evaluation criteria (difference in discs, square weights and corner mobility).

Tables and plots in the project report are automatically created from CSV files stored in the ‘results/’ directory using scripts ‘experiments/make_tables.py’ and ‘experiments/plots.py’.

## Setup

Python 3.12 is required. Also, git has to be available as the ‘aima’ package is pulled from a specific version on GitHub. The code uses a CUDA device when one is available and the CPU otherwise, and it logs which one it used.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Running the tests

Run `python -m pytest -q` from this folder; there are 166 tests which take around 5 minutes.

## Reproducing the results

All commands are executed from within this directory. Constants are defined in config.py.

1. Optimizer, regularisation and search constants. Additional rows are added to results/tuning.csv.

```
python -m learning.tune grid2 --retune
python -m learning.tune runner_up --retune
python -m learning.tune veto --retune
python -m learning.tune lambda --retune
python -m learning.tune pilots --retune
```

2. Training. Two runs with different seeds, `v2` and `v2_seed2`. The time budget ended both runs after iteration 20 of 25 planned, and the weights of iteration 20 of `v2` are in `models/final.pt`.

```
python -m learning.train v2 --seed 4511 --log results/training_log.csv --info results/run_info.json --budget-hours 3.25 --workers 8
python -m learning.train v2_seed2 --seed 104511 --log runs/v2_seed2/training_log.csv --info runs/v2_seed2/run_info.json --budget-hours 3.25 --workers 8
```

3. Timing. The simulations per second of the search on each device; this writes `results/timing.csv`.

```
python -c "from learning.puct import measure_timing; measure_timing()"
```

4. Matches and ratings. This plays the missing games into `results/games.csv` (5,400 in total) and fits the ratings into `results/elo.csv`.

```
python -m experiments.run_all --train-run v2 --seed2-run v2_seed2 --hard-stop 2099-01-01T00:00:00 --train-hard-stop 2099-01-01T00:00:00
```

run_all takes --hard-stop and --train-hard-stop, and the defaults expired on 2026-12-18, so a later run has to pass them as above.

5. Tables and figures only (a few seconds). Nothing is played or trained.

```
python -m experiments.make_tables
python -m experiments.plots
```

## Layout

```
config.py            constants and file locations
othello/             rules, state and the aima Game subclass
agents/              evaluation functions, random, greedy and alpha-beta players, plain MCTS
learning/            network, PUCT search, self-play, training and tuning
experiments/         matches, statistics, the chain driver, tables and plots
tests/               the 166 tests
results/             CSV files and run_info.json (run1/ holds the first run)
models/              final.pt, the weights used in the matches
runs/                checkpoints and driver state (not tracked)
report/              LaTeX source, bibliography, generated tables and figures
```

## The first run and a known gap

The directory results/run1/ stores a previous full run, kept for reference: the neural network produced identical responses for all positions since the learning rate was set using information from a pre-trained network. The games involving the learned agent were re-run with corrected processes (checking for live-ness during both training and further testing), and that second run is stored in results/. The file runs/pilot/it_4.pt is not tracked and there is no command within this collection which will re-create it. Information about the processes that used it is recorded in results/tuning.csv, allowing verification of the optimised parameters without having to re-perform them.

## Sources

- Course lectures and discussions (game search, alpha-beta, Monte Carlo tree search, UCB1, evaluation functions).
- Russell and Norvig, Artificial Intelligence: A Modern Approach.
- aima-python, `aima/games.py` at commit f104e03: the `Game` base class and the search patterns.
- Silver et al., "Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm" (arXiv:1712.01815).
- Boige, Boumaza and Scherrer, "The Surprising Effectiveness of Approximate Value Iteration in Self-Play" (arXiv:2609.09094).

# A mini-AlphaZero for 6x6 Othello

Final project for CSCI 4511W at the University of Minnesota. Single author: Anant Gupta.

## What this is

A small convolutional network with a value head and a policy head guides Monte Carlo tree search on 6x6 Othello. The network is trained by self-play in PyTorch. The learned player is then compared in a round robin against hand-crafted players: a random player, a greedy one-ply player, plain Monte Carlo tree search with random playouts, and depth-limited alpha-beta search with three evaluation functions.

## Status

In progress. There are no results yet, and this file makes no claims about how any player performs. The code, the tests and the results files are added as the work is done.

## Setup

The project targets Python 3.12.

```
pip install -r requirements.txt
```

The project is meant to run on the CPU when no CUDA device is available.

## Running the tests

Run everything from this folder.

```
python -m pytest -q
```

The tests cover the board, the evaluations, the baselines, the search, the network, the self-play and the training code.

## Planned layout

This tree is the plan, not the current state of the folder.

```
.gitignore
.gitattributes
pytest.ini
requirements.txt
README.md
config.py
othello/
  __init__.py
  board.py
agents/
  __init__.py
  evaluations.py
  baselines.py
  mcts.py
learning/
  __init__.py
  network.py
  puct.py
  selfplay.py
  train.py
  tune.py
experiments/
  __init__.py
  matches.py
  round_robin.py
  ablations.py
  cross_inference.py
  stats.py
  plots.py
  make_tables.py
tests/
  reference_othello.py
  test_board.py
  test_evaluations.py
  test_baselines.py
  test_mcts.py
  test_matches.py
  test_network.py
  test_puct.py
  test_selfplay.py
  test_train.py
  test_tune.py
  test_stats.py
results/        CSV files and run_info.json
models/         final weights, if small
runs/           checkpoints during training (not tracked)
report/
  main.tex
  citations.bib
  tables/
  figures/
  main.pdf
```

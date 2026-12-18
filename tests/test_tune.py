import csv

import torch

from config import BASE_SEED
from learning.tune import TUNING_COLUMNS, build_dataset, pick_winner, prepare, rank, run_grid, run_trial


def test_dataset_is_cached_and_split_is_fixed(tmp_path):
    cache = tmp_path / "data.pt"
    first = build_dataset(games=3, sims=4, cache=cache)
    second = build_dataset(games=3, sims=4, cache=cache)
    assert cache.exists()
    assert [g["moves"] for g in first] == [g["moves"] for g in second]
    train_a, validation_a = prepare(first, "cpu")
    train_b, validation_b = prepare(second, "cpu")
    assert torch.equal(validation_a[0], validation_b[0]) and torch.equal(train_a[2], train_b[2])
    assert validation_a[0].shape[0] > 0 and train_a[0].shape[0] > validation_a[0].shape[0]


def test_a_trial_is_deterministic_for_the_same_settings(tmp_path):
    data = build_dataset(games=3, sims=4, cache=tmp_path / "d.pt")
    train, validation = prepare(data, "cpu")
    one = run_trial(train, validation, 0.9, 0.05, "constant", 16, steps=6, seed=BASE_SEED)
    two = run_trial(train, validation, 0.9, 0.05, "constant", 16, steps=6, seed=BASE_SEED)
    assert one["validation_loss"] == two["validation_loss"]


def test_grid_writes_one_row_per_trial_plus_decay_arms(tmp_path):
    data = build_dataset(games=3, sims=4, cache=tmp_path / "d.pt")
    train, validation = prepare(data, "cpu")
    path = tmp_path / "tuning.csv"
    rows = run_grid(train, validation, path=path, momenta=(0.0, 0.9), rates=(0.05, 0.02), batches=(16,), steps=5,
                    decay_arms=2)
    written = list(csv.DictReader(open(path)))
    assert len(rows) == len(written) == 2 * 2 * 1 + 2
    assert list(written[0].keys()) == TUNING_COLUMNS
    assert [r["schedule"] for r in written].count("step_decay") == 2


def test_winner_is_the_lowest_loss_with_ties_to_larger_momentum_then_smaller_rate():
    rows = [
        {"momentum": 0.5, "learning_rate": 0.1, "validation_loss": 1.0},
        {"momentum": 0.9, "learning_rate": 0.1, "validation_loss": 1.0},
        {"momentum": 0.9, "learning_rate": 0.05, "validation_loss": 1.0},
        {"momentum": 0.99, "learning_rate": 0.2, "validation_loss": 1.2},
    ]
    assert pick_winner(rows) == rows[2]
    assert rank(rows)[-1] == rows[3]

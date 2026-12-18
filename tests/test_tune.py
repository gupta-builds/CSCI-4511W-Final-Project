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
    assert repr(one["validation_loss"]) == repr(two["validation_loss"])


def fake_trial(train, validation, momentum, lr, schedule, batch_size, steps=300, seed=0, l2=0.0):
    loss = 2.0 + lr + 0.01 * (schedule == "step_decay") - 0.1 * momentum
    return {"momentum": momentum, "learning_rate": lr, "schedule": schedule, "batch_size": batch_size,
            "steps": steps, "validation_loss": loss, "seconds": 0.0}


def test_grid_writes_one_row_per_trial_plus_decay_arms(tmp_path, monkeypatch):
    import learning.tune as tune
    monkeypatch.setattr(tune, "run_trial", fake_trial)
    path = tmp_path / "tuning.csv"
    rows = run_grid(None, None, path=path, momenta=(0.0, 0.9), rates=(0.05, 0.02), batches=(16,), steps=5,
                    decay_arms=2)
    written = list(csv.DictReader(open(path)))
    assert len(rows) == len(written) == 2 * 2 * 1 + 2
    assert list(written[0].keys()) == TUNING_COLUMNS
    assert [r["schedule"] for r in written].count("step_decay") == 2
    assert all(r["kind"] == "grid" for r in written)


def test_refine_extends_the_grid_when_the_winner_is_on_an_edge(tmp_path, monkeypatch):
    import learning.tune as tune
    monkeypatch.setattr(tune, "run_trial", fake_trial)
    path = tmp_path / "tuning.csv"
    run_grid(None, None, path=path, momenta=(0.9,), rates=(0.2, 0.1), batches=(128,), steps=5, decay_arms=1)
    tune.migrate(path)
    result = tune.refine(None, None, path=path)
    written = list(csv.DictReader(open(path)))
    steps = [int(r["steps"]) for r in written]
    assert steps.count(1200) >= 3
    assert result["edges"]["smallest_batch"] in (True, False)


def test_winner_is_the_lowest_loss_with_ties_to_larger_momentum_then_smaller_rate():
    rows = [
        {"momentum": 0.5, "learning_rate": 0.1, "validation_loss": 1.0},
        {"momentum": 0.9, "learning_rate": 0.1, "validation_loss": 1.0},
        {"momentum": 0.9, "learning_rate": 0.05, "validation_loss": 1.0},
        {"momentum": 0.99, "learning_rate": 0.2, "validation_loss": 1.2},
    ]
    assert pick_winner(rows) == rows[2]
    assert rank(rows)[-1] == rows[3]


def test_a_diverged_trial_is_logged_as_nan_and_never_wins(tmp_path):
    from learning.tune import finite
    data = build_dataset(games=3, sims=4, cache=tmp_path / "d.pt")
    train, validation = prepare(data, "cpu")
    row = run_trial(train, validation, 0.99, 1e6, "constant", 16, steps=20)
    assert row["validation_loss"] != row["validation_loss"]
    good = {"momentum": 0.0, "learning_rate": 0.01, "validation_loss": 5.0}
    assert pick_winner([row, good]) == good
    assert finite([row]) == []


def test_migrate_changes_only_the_header_and_old_rows_read_as_grid(tmp_path):
    from learning.tune import migrate, read_rows
    path = tmp_path / "t.csv"
    old = ("momentum,learning_rate,schedule,batch_size,steps,validation_loss,seconds\n"
           "0.9,0.2,constant,128,300,2.5,1.0\n0.95,0.1,step_decay,64,300,2.4,2.0\n")
    path.write_text(old, newline="")
    migrate(path)
    text = path.read_text()
    assert text.split("\n", 1)[0] == ",".join(TUNING_COLUMNS)
    assert text.split("\n", 1)[1] == old.split("\n", 1)[1]
    migrate(path)
    assert path.read_text() == text
    assert [r["kind"] for r in read_rows(path)] == ["grid", "grid"]


def test_decision_rule_keeps_the_reference_unless_the_margin_is_met():
    from learning.tune import choose_value

    def table(*scores):
        return [{"c_puct": c, "pilot_score": v} for c, v in zip((1.0, 2.0, 3.0, 5.0), scores)]

    assert choose_value(table(0.60, 0.64, 0.55, 0.60), 3.0, "c_puct") == 3.0
    assert choose_value(table(0.60, 0.65, 0.55, 0.60), 3.0, "c_puct") == 2.0
    assert choose_value(table(0.70, 0.65, 0.55, 0.75), 3.0, "c_puct") == 5.0
    assert choose_value(table(0.70, 0.70, 0.55, 0.70), 3.0, "c_puct") == 1.0
    sims = [{"sims": 50, "pilot_score": 0.7}, {"sims": 100, "pilot_score": 0.55}, {"sims": 200, "pilot_score": 0.7}]
    assert choose_value(sims, 100, "sims") == 50
    sims[0]["pilot_score"] = 0.6
    assert choose_value(sims, 100, "sims") == 200


def test_lambda_ties_go_to_the_larger_value(tmp_path, monkeypatch):
    import learning.tune as tune
    values = {0.0: 2.5, 1e-5: 2.4, 1e-4: 2.4, 1e-3: 2.6}
    monkeypatch.setattr(tune, "run_trial", lambda *a, l2=0.0, **k: {**fake_trial(*a), "validation_loss": values[l2]})
    winner = {"momentum": 0.9, "learning_rate": 0.05, "schedule": "constant", "batch_size": 16}
    best, rows = tune.run_lambda(None, None, winner, path=tmp_path / "t.csv")
    written = list(csv.DictReader(open(tmp_path / "t.csv")))
    assert [r["kind"] for r in written] == ["lambda"] * 4
    assert [float(r["lam"]) for r in written] == [0.0, 1e-5, 1e-4, 1e-3]
    assert best["lam"] == 1e-4


def test_confirmation_uses_distinct_configurations_and_falls_back_when_all_diverge(tmp_path, monkeypatch):
    import learning.tune as tune
    from learning.tune import distinct
    monkeypatch.setattr(tune, "run_trial", lambda *a, **k: {**fake_trial(*a), "validation_loss": float("nan")})
    one = {"momentum": 0.9, "learning_rate": 0.3, "schedule": "constant", "batch_size": 128, "validation_loss": 2.0}
    rows = [one, dict(one, validation_loss=2.1), dict(one, learning_rate=0.5, validation_loss=2.2),
            dict(one, learning_rate=0.2, validation_loss=2.3)]
    assert [r["learning_rate"] for r in distinct(rows, 3)] == [0.3, 0.5, 0.2]
    result = tune.choose_optimizer(None, None, rows, path=tmp_path / "t.csv")
    assert result["fallback"] is True
    assert result["winner"] == one
    assert len(list(csv.DictReader(open(tmp_path / "t.csv")))) == 3

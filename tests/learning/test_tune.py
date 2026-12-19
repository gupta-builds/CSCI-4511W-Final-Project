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


def test_refine_adds_a_larger_rate_row_when_the_winner_is_on_the_top_edge(tmp_path, monkeypatch):
    import learning.tune as tune

    def larger_rate_is_better(train, validation, momentum, lr, schedule, batch_size, steps=300, seed=0, l2=0.0):
        return {**fake_trial(train, validation, momentum, lr, schedule, batch_size, steps, seed), "validation_loss": 2.0 - lr}

    monkeypatch.setattr(tune, "run_trial", larger_rate_is_better)
    path = tmp_path / "tuning.csv"
    run_grid(None, None, path=path, momenta=(0.9,), rates=(0.2, 0.1), batches=(128,), steps=5, decay_arms=1)
    tune.migrate(path)
    result = tune.refine(None, None, path=path)
    written = list(csv.DictReader(open(path)))
    assert [int(r["steps"]) for r in written].count(1200) >= 3
    assert any(r["learning_rate"] == "0.8" for r in written)
    assert 0.8 in result["rates"]
    assert result["winner"]["learning_rate"] == 0.8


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


def test_a_trial_records_the_liveness_it_measured(tmp_path, monkeypatch):
    import learning.tune as tune
    data = build_dataset(games=3, sims=4, cache=tmp_path / "d.pt")
    train, validation = prepare(data, "cpu")
    for stats, alive in (({"value_std": 0.5, "logit_std": 0.2}, True), ({"value_std": 0.0, "logit_std": 0.0}, False)):
        monkeypatch.setattr(tune, "liveness", lambda net, probe=None, stats=stats: stats)
        row = run_trial(train, validation, 0.9, 0.05, "constant", 16, steps=6, seed=BASE_SEED)
        assert (row["value_std"], row["logit_std"], row["alive"]) == (stats["value_std"], stats["logit_std"], alive)


def test_a_dead_trial_with_the_lowest_loss_never_wins():
    from learning.tune import finite

    dead = {"momentum": 0.9, "learning_rate": 0.8, "validation_loss": 1.0, "alive": False}
    live = {"momentum": 0.9, "learning_rate": 0.1, "validation_loss": 2.0, "alive": True}
    assert pick_winner([dead, live]) == live
    assert finite([dead]) == []
    assert rank([dead, live]) == [live]


def liveness_trial(train, validation, momentum, lr, schedule, batch_size, steps=300, seed=0, l2=0.0):
    row = fake_trial(train, validation, momentum, lr, schedule, batch_size, steps, seed, l2)
    row["alive"] = lr <= 0.1
    row["value_std"] = 0.5 if row["alive"] else 0.0
    row["logit_std"] = 0.2 if row["alive"] else 0.0
    return row


def test_grid2_keeps_old_rows_logs_the_kind_and_picks_a_live_winner(tmp_path, monkeypatch):
    import learning.tune as tune
    monkeypatch.setattr(tune, "run_trial", liveness_trial)
    monkeypatch.setattr(tune, "TUNE_MOMENTUM", (0.0, 0.9))
    monkeypatch.setattr(tune, "TUNE_RATES", (0.2, 0.1, 0.05))
    monkeypatch.setattr(tune, "TUNE_BATCHES", (16,))
    path = tmp_path / "tuning.csv"
    path.write_text(",".join(TUNING_COLUMNS[:12]) + "\n0.9,0.8,constant,128,300,2.5,1.0,grid,,,,\n")
    tune.migrate(path)
    result = tune.run_grid2(None, None, path=path)
    written = list(csv.DictReader(open(path)))
    assert written[0]["kind"] == "grid" and written[0]["learning_rate"] == "0.8" and written[0]["alive"] is None
    new = written[1:]
    assert all(r["kind"] == "grid2" for r in new) and all(r["alive"] in ("True", "False") for r in new)
    assert len(new) == 6 + 3 + 3
    assert result["winner"]["alive"] and result["winner"]["learning_rate"] <= 0.1
    assert result["runner_up"]["alive"] and result["runner_up"] != result["winner"]
    assert all(r["alive"] for r in result["confirmed"])


def test_the_veto_takes_the_runner_up_only_when_the_winner_dies():
    from learning.tune import choose_after_veto

    assert choose_after_veto("w", "r", True, True) == "w"
    assert choose_after_veto("w", "r", True, False) == "w"
    assert choose_after_veto("w", "r", False, True) == "r"
    assert choose_after_veto("w", "r", False, False) is None
    assert choose_after_veto("w", None, False, False) is None


def test_a_dead_network_never_qualifies_in_a_pilot_choice():
    from learning.tune import choose_value

    rows = [{"c_puct": 3.0, "pilot_score": 0.5, "alive": True}, {"c_puct": 1.0, "pilot_score": 0.9, "alive": False},
            {"c_puct": 2.0, "pilot_score": 0.65, "alive": True}]
    assert choose_value(rows, 3.0, "c_puct") == 2.0
    rows[2]["alive"] = False
    assert choose_value(rows, 3.0, "c_puct") == 3.0


def test_a_lambda_trial_that_is_dead_is_never_chosen(tmp_path, monkeypatch):
    import learning.tune as tune

    def trial(train, validation, momentum, lr, schedule, batch_size, steps=300, seed=0, l2=0.0):
        row = fake_trial(train, validation, momentum, lr, schedule, batch_size, steps, seed)
        row["validation_loss"] = 2.0 - l2
        row["alive"] = l2 < 1e-3
        return row

    monkeypatch.setattr(tune, "run_trial", trial)
    winner = {"momentum": 0.9, "learning_rate": 0.1, "schedule": "constant", "batch_size": 16}
    best, rows = tune.run_lambda(None, None, winner, path=tmp_path / "t.csv", kind="lambda2")
    assert best["lam"] == 1e-4 and len(rows) == 4
    assert all(r["kind"] == "lambda2" for r in csv.DictReader(open(tmp_path / "t.csv")))


def test_the_fallback_runner_up_skips_the_winner_and_settings_confirmed_dead():
    from learning.tune import fallback_runner_up

    def row(m, lr, loss, steps=300, alive=True):
        return {"momentum": m, "learning_rate": lr, "schedule": "constant", "batch_size": 128, "steps": steps,
                "validation_loss": loss, "alive": alive}

    rows = [row(0.9, 0.1, 2.0), row(0.5, 0.05, 2.1), row(0.0, 0.01, 2.2), row(0.9, 0.05, float("nan")),
            row(0.9, 0.1, 2.0, 1200, False)]
    confirmed = [rows[4], row(0.5, 0.05, 2.3, 1200)]
    runner = fallback_runner_up(rows, confirmed, row(0.5, 0.05, 2.3, 1200))
    assert (runner["momentum"], runner["learning_rate"]) == (0.0, 0.01)
    assert fallback_runner_up(rows[:2], confirmed, row(0.5, 0.05, 2.3, 1200)) is None

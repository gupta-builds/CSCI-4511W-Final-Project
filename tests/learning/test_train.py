import csv
import json

import pytest
import torch

from config import BASE_SEED
from learning.network import OthelloNet, encode
from learning.selfplay import generate_games
from learning.train import (DeadNetworkError, Replay, data_loss, is_alive, learning_rate, liveness, load_net,
                            make_optimizer, migrate_log, probe_planes, run_training, split_games, stack_games,
                            train_steps, validation_loss)
from othello.board import Othello

GAME = Othello()


class FixedNet:
    def __init__(self, logits, value):
        self.logits = logits
        self.value = value

    def __call__(self, planes):
        count = planes.shape[0]
        return self.logits.expand(count, 36), self.value.expand(count)


def tiny_data(games=3, sims=4):
    torch.manual_seed(BASE_SEED)
    return generate_games(OthelloNet().eval(), games, seed=BASE_SEED, sims=sims)


def test_loss_matches_a_hand_calculation():
    planes = encode(GAME.initial).unsqueeze(0)
    pi = torch.zeros(1, 36)
    pi[0, 8] = 1.0
    net = FixedNet(torch.zeros(1, 36), torch.tensor([0.5]))
    value_loss, policy_loss = data_loss(net, planes, pi, torch.tensor([1.0]))
    assert float(value_loss) == pytest.approx(0.25)
    assert float(policy_loss) == pytest.approx(1.3862944, abs=1e-5)


def test_policy_loss_depends_on_the_sign_of_z_through_the_value_only():
    planes = encode(GAME.initial).unsqueeze(0)
    pi = torch.zeros(1, 36)
    pi[0, 8] = 1.0
    net = FixedNet(torch.zeros(1, 36), torch.tensor([0.5]))
    win = data_loss(net, planes, pi, torch.tensor([1.0]))
    loss = data_loss(net, planes, pi, torch.tensor([-1.0]))
    assert float(win[0]) == pytest.approx(0.25) and float(loss[0]) == pytest.approx(2.25)
    assert float(win[1]) == float(loss[1])


def test_learning_rate_schedule():
    assert [learning_rate(s, 100, 0.1, "constant") for s in (0, 60, 90)] == [0.1, 0.1, 0.1]
    assert learning_rate(49, 100, 0.1, "step_decay") == pytest.approx(0.1)
    assert learning_rate(50, 100, 0.1, "step_decay") == pytest.approx(0.01)
    assert learning_rate(80, 100, 0.1, "step_decay") == pytest.approx(0.001)


def test_replay_keeps_the_newest_positions():
    replay = Replay(window=5)
    for start in (0, 3, 6):
        count = 3
        replay.add(torch.full((count, 4, 6, 6), float(start)), torch.zeros(count, 36),
                   torch.arange(start, start + count, dtype=torch.float32))
    assert len(replay) == 5
    assert replay.z.tolist() == [4.0, 5.0, 6.0, 7.0, 8.0]
    planes, pi, z = replay.sample(7, torch.Generator().manual_seed(1))
    assert planes.shape == (7, 4, 6, 6) and z.shape == (7,)


def test_split_holds_out_whole_games():
    games = [{"id": i} for i in range(10)]
    train, validation = split_games(games, 0.1, seed=BASE_SEED)
    assert len(validation) == 1 and len(train) == 9
    assert not set(g["id"] for g in train) & set(g["id"] for g in validation)
    train, validation = split_games(games[:2], 0.1, seed=BASE_SEED)
    assert len(validation) == 1 and len(train) == 1


def test_training_lowers_the_loss_on_a_small_dataset():
    data = tiny_data()
    planes, pi, z = stack_games(data)
    torch.manual_seed(BASE_SEED)
    net = OthelloNet()
    before = validation_loss(net, planes, pi, z)
    replay = Replay()
    replay.add(planes, pi, z)
    optimizer = make_optimizer(net, 0.05, 0.9)
    train_steps(net, optimizer, replay, 60, 32, torch.Generator().manual_seed(1), 0.05, "constant")
    assert validation_loss(net, planes, pi, z) < before


def test_run_training_on_tiny_settings(tmp_path):
    log = tmp_path / "log.csv"
    info = tmp_path / "info.json"
    rows = run_training(run="tiny", iterations=2, games=2, steps=3, sims=4, window=1000, batch_size=16,
                        log_path=log, run_dir=tmp_path / "runs", info_path=info, liveness_patience=None)
    assert [r["iteration"] for r in rows] == [1, 2]
    written = list(csv.DictReader(open(log)))
    assert list(written[0].keys()) == ["run", "iteration", "games", "positions", "train_loss", "validation_loss",
                                       "seconds", "value_std", "logit_std"]
    assert all(float(r["value_std"]) >= 0 and float(r["logit_std"]) >= 0 for r in written)
    assert len(written) == 2 and all(float(r["validation_loss"]) > 0 for r in written)
    for k in (1, 2):
        assert (tmp_path / "runs" / "tiny" / f"it_{k}.pt").exists()
    net = load_net(tmp_path / "runs" / "tiny" / "it_2.pt")
    assert isinstance(net, OthelloNet) and not net.training
    meta = json.load(open(info))
    assert meta["run"] == "tiny" and meta["device"] in ("cpu", "cuda") and meta["base_seed"] == BASE_SEED
    assert isinstance(meta["dirty"], bool)
    assert "commit" in meta and "torch" in meta and meta["constants"]["BASE_SEED"] == BASE_SEED


def test_dirty_flag_follows_git_status(monkeypatch):
    import subprocess
    from learning import train

    class Done:
        def __init__(self, text):
            self.stdout = text

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Done(" M config.py\n"))
    assert train.tree_is_dirty() is True
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Done(""))
    assert train.tree_is_dirty() is False

    def fail(*a, **k):
        raise OSError

    monkeypatch.setattr(subprocess, "run", fail)
    assert train.tree_is_dirty() is True


def test_budget_stops_the_run_and_writes_the_marker(tmp_path):
    rows = run_training(run="cut", iterations=5, games=2, steps=3, sims=4, window=1000, batch_size=16,
                        log_path=tmp_path / "log.csv", run_dir=tmp_path / "runs", info_path=tmp_path / "info.json",
                        budget_s=0.001)
    assert len(rows) == 1
    marker = json.load(open(tmp_path / "runs" / "cut" / "done.json"))
    assert marker["reason"] == "budget" and marker["iterations_done"] == 1 and marker["iterations_planned"] == 5
    assert marker["final_checkpoint"] == "it_1.pt"
    assert (tmp_path / "runs" / "cut" / "it_1.pt").exists()
    assert json.load(open(tmp_path / "info.json"))["settings"]["budget_s"] == 0.001


def test_a_finished_run_writes_a_complete_marker(tmp_path):
    run_training(run="full", iterations=2, games=2, steps=3, sims=4, window=1000, batch_size=16,
                 log_path=tmp_path / "log.csv", run_dir=tmp_path / "runs", info_path=tmp_path / "info.json",
                 budget_s=3600, seed=BASE_SEED + 7, liveness_patience=None)
    marker = json.load(open(tmp_path / "runs" / "full" / "done.json"))
    assert marker["reason"] == "complete" and marker["iterations_done"] == 2
    assert marker["final_checkpoint"] == "it_2.pt"
    assert json.load(open(tmp_path / "info.json"))["settings"]["seed"] == BASE_SEED + 7


def test_main_reads_seed_log_info_and_budget(monkeypatch, tmp_path):
    from learning import train

    seen = {}
    monkeypatch.setattr(train, "run_training", lambda **kw: seen.update(kw))
    monkeypatch.setattr("sys.argv", ["train", "second", "--seed", "9", "--log", str(tmp_path / "l.csv"),
                                     "--info", str(tmp_path / "i.json"), "--budget-hours", "0.5"])
    train.main()
    assert seen["run"] == "second" and seen["seed"] == 9 and seen["budget_s"] == 1800
    assert seen["log_path"] == tmp_path / "l.csv" and seen["info_path"] == tmp_path / "i.json"


def constant_net():
    net = OthelloNet().eval()
    for parameter in net.parameters():
        torch.nn.init.zeros_(parameter)
    return net


def test_the_probe_set_is_fixed_and_has_distinct_positions():
    first = probe_planes()
    second = probe_planes()
    assert first.shape == (400, 4, 6, 6) and first is second
    assert len({tuple(p.flatten().tolist()) for p in first}) == 400
    assert not torch.equal(first, probe_planes(400, 99))


def test_liveness_tells_a_constant_network_from_a_varying_one():
    dead = liveness(constant_net())
    assert dead["value_std"] == 0.0 and dead["logit_std"] == 0.0 and not is_alive(dead)
    torch.manual_seed(BASE_SEED)
    varying = OthelloNet()
    varying.train()
    stats = liveness(varying)
    assert varying.training
    assert stats["logit_std"] > 0 and stats["value_std"] > 0


def test_is_alive_needs_both_thresholds():
    assert is_alive({"value_std": 0.6, "logit_std": 0.2})
    assert not is_alive({"value_std": 0.04, "logit_std": 0.2})
    assert not is_alive({"value_std": 0.6, "logit_std": 0.009})
    assert not is_alive({"value_std": float("nan"), "logit_std": 0.2})


def run_with_stats(tmp_path, monkeypatch, sequence, **kwargs):
    from learning import train

    stats = iter(sequence)
    monkeypatch.setattr(train, "liveness", lambda net, probe=None: next(stats))
    return run_training(run="guard", iterations=len(sequence), games=2, steps=2, sims=3, window=1000, batch_size=8,
                        log_path=tmp_path / "log.csv", run_dir=tmp_path / "runs", info_path=tmp_path / "info.json",
                        **kwargs)


DEAD = {"value_std": 0.0, "logit_std": 0.0}
LIVE = {"value_std": 0.5, "logit_std": 0.2}


def test_two_dead_iterations_in_a_row_stop_the_run_with_a_clear_error(tmp_path, monkeypatch):
    with pytest.raises(DeadNetworkError, match="same output for every position"):
        run_with_stats(tmp_path, monkeypatch, [LIVE, DEAD, DEAD, LIVE])
    written = list(csv.DictReader(open(tmp_path / "log.csv")))
    assert len(written) == 3 and float(written[-1]["value_std"]) == 0.0
    marker = json.load(open(tmp_path / "runs" / "guard" / "done.json"))
    assert marker["reason"] == "dead" and marker["iterations_done"] == 3


def test_one_dead_iteration_between_live_ones_does_not_stop_the_run(tmp_path, monkeypatch):
    rows = run_with_stats(tmp_path, monkeypatch, [DEAD, LIVE, DEAD, LIVE])
    assert len(rows) == 4


def test_a_value_below_its_threshold_alone_counts_as_dead(tmp_path, monkeypatch):
    low_value = {"value_std": 0.049, "logit_std": 0.3}
    low_logit = {"value_std": 0.5, "logit_std": 0.009}
    with pytest.raises(DeadNetworkError):
        run_with_stats(tmp_path, monkeypatch, [low_value, low_logit])


def test_the_guard_can_be_switched_off_for_diagnosis(tmp_path, monkeypatch):
    rows = run_with_stats(tmp_path, monkeypatch, [DEAD, DEAD, DEAD], liveness_patience=None)
    assert len(rows) == 3


def test_a_log_with_the_old_header_stays_readable_after_new_rows_are_appended(tmp_path):
    from learning.train import append_log

    path = tmp_path / "log.csv"
    path.write_text("run,iteration,games,positions,train_loss,validation_loss,seconds\r\nold,1,10,320,1.5,2.5,9.0\r\n",
                    newline="")
    migrate_log(path)
    append_log(path, {"run": "new", "iteration": 1, "games": 4, "positions": 100, "train_loss": 1.0,
                      "validation_loss": 2.0, "seconds": 3.0, "value_std": 0.4, "logit_std": 0.1})
    rows = list(csv.DictReader(open(path)))
    assert [r["run"] for r in rows] == ["old", "new"]
    assert rows[0]["validation_loss"] == "2.5" and rows[0]["value_std"] is None
    assert rows[1]["value_std"] == "0.4" and list(rows[1].keys())[-2:] == ["value_std", "logit_std"]


def test_a_warm_start_loads_the_given_checkpoint(tmp_path):
    from learning.train import save_checkpoint

    torch.manual_seed(5)
    source = OthelloNet()
    save_checkpoint(tmp_path / "start.pt", source, 4)
    rows = run_training(run="warm", iterations=1, games=2, steps=0, sims=3, window=1000, batch_size=8, lr=0.0,
                        log_path=tmp_path / "log.csv", run_dir=tmp_path / "runs", info_path=tmp_path / "info.json",
                        init_checkpoint=tmp_path / "start.pt", liveness_patience=None)
    warmed = load_net(tmp_path / "runs" / "warm" / "it_1.pt")
    expected = liveness(source)
    assert rows[0]["value_std"] == pytest.approx(expected["value_std"], abs=1e-4)
    assert rows[0]["logit_std"] == pytest.approx(expected["logit_std"], abs=1e-4)
    assert isinstance(warmed, OthelloNet)


def test_a_run_with_two_workers_logs_liveness_and_records_the_worker_count(tmp_path):
    rows = run_training(run="pool", iterations=2, games=4, steps=3, sims=4, window=1000, batch_size=16,
                        log_path=tmp_path / "log.csv", run_dir=tmp_path / "runs", info_path=tmp_path / "info.json",
                        workers=2, liveness_patience=None)
    assert [r["iteration"] for r in rows] == [1, 2] and all(r["positions"] > 0 for r in rows)
    assert json.load(open(tmp_path / "info.json"))["settings"]["workers"] == 2
    written = list(csv.DictReader(open(tmp_path / "log.csv")))
    assert len(written) == 2 and float(written[0]["logit_std"]) >= 0


def test_a_run_with_workers_matches_the_single_process_run_exactly(tmp_path):
    kwargs = dict(iterations=1, games=4, steps=3, sims=4, window=1000, batch_size=16, liveness_patience=None)
    one = run_training(run="a", log_path=tmp_path / "a.csv", run_dir=tmp_path / "ra", info_path=tmp_path / "ia.json",
                       workers=1, **kwargs)
    two = run_training(run="b", log_path=tmp_path / "b.csv", run_dir=tmp_path / "rb", info_path=tmp_path / "ib.json",
                       workers=2, **kwargs)
    assert one[0]["positions"] == two[0]["positions"]
    assert one[0]["validation_loss"] == two[0]["validation_loss"]

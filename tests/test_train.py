import csv
import json

import pytest
import torch

from config import BASE_SEED
from learning.network import OthelloNet, encode
from learning.selfplay import generate_games
from learning.train import (Replay, data_loss, learning_rate, load_net, make_optimizer, run_training, split_games,
                            stack_games, train_steps, validation_loss)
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
                        log_path=log, run_dir=tmp_path / "runs", info_path=info)
    assert [r["iteration"] for r in rows] == [1, 2]
    written = list(csv.DictReader(open(log)))
    assert list(written[0].keys()) == ["run", "iteration", "games", "positions", "train_loss", "validation_loss",
                                       "seconds"]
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
                 budget_s=3600, seed=BASE_SEED + 7)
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

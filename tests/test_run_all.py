import csv
import json
import sys
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
import torch

import experiments.run_all as run_all
import experiments.runners as runners
from experiments.matches import GAME_COLUMNS
from experiments.run_all import (ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ChainStopped, Driver, SleepGuard, cpu_percent,
                                 pid_alive, read_pids)
from learning.network import OthelloNet
from learning.train import save_checkpoint

START = datetime(2026, 12, 18, 5, 0, 0)
TINY = 0.002
LIVE = {"value_std": 0.5, "logit_std": 0.2}
DEAD = {"value_std": 0.0, "logit_std": 0.0}


class Clock:
    def __init__(self, moment=START):
        self.moment = moment

    def __call__(self):
        return self.moment

    def sleep(self, seconds):
        self.moment += timedelta(seconds=seconds)


def make_options(tmp_path, **overrides):
    values = dict(out=tmp_path / "out", smoke=True, final_ckpt=None, seed2_ckpt=None, train_run="final",
                  seed2_run="seed2", hard_stop="2026-12-18T15:00:00", train_hard_stop="2026-12-18T10:00:00",
                  budget=TINY)
    values.update(overrides)
    return SimpleNamespace(**values)


def make_driver(tmp_path, clock=None, **kwargs):
    clock = clock or Clock()
    options = kwargs.pop("options", None) or make_options(tmp_path)
    kwargs.setdefault("live_fn", lambda path: LIVE)
    driver = Driver(options, clock=clock, sleep=clock.sleep, load=lambda: 12.0, **kwargs)
    driver.runs_dir = tmp_path / "runs"
    driver.runs_dir.mkdir(exist_ok=True)
    return driver


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ckpts")
    torch.manual_seed(1)
    save_checkpoint(folder / "a.pt", OthelloNet(), 1)
    torch.manual_seed(2)
    save_checkpoint(folder / "b.pt", OthelloNet(), 1)
    return folder / "a.pt", folder / "b.pt"


@pytest.fixture
def small_round_robin(monkeypatch):
    monkeypatch.setattr(runners, "round_robin_pairings",
                        lambda: [("random", "greedy"), ("greedy", "learned"), ("random", "ab_disc")])
    monkeypatch.setattr(runners, "SMOKE_OPENINGS", 2)


def write_games(path, count_openings, pairings):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(GAME_COLUMNS)]
    for opening in range(count_openings):
        for a, b in pairings:
            for black, white in ((a, b), (b, a)):
                lines.append(",".join([f"{a}_vs_{b}", str(opening), black, white, a] + ["0"] * 13))
    path.write_text("\n".join(lines) + "\n")


def test_the_sleep_guard_sets_and_clears_the_execution_state_even_after_an_error():
    calls = []
    with pytest.raises(RuntimeError):
        with SleepGuard(calls.append):
            raise RuntimeError
    assert calls == [ES_CONTINUOUS | ES_SYSTEM_REQUIRED, ES_CONTINUOUS]
    assert ES_CONTINUOUS == 0x80000000 and ES_SYSTEM_REQUIRED == 0x1


@pytest.mark.skipif(sys.platform != "win32", reason="Windows system calls")
def test_the_windows_helpers_report_a_load_and_a_live_process():
    import os
    percent = cpu_percent(0.1)
    assert percent is None or 0.0 <= percent <= 100.0
    assert pid_alive(os.getpid())
    assert not pid_alive(0x7FFFFFF0)
    assert run_all.set_execution_state(ES_CONTINUOUS) is not None


def test_read_pids_takes_the_python_child_of_each_run(tmp_path):
    path = tmp_path / "pids.txt"
    path.write_text("final launched 2026-12-18 00:36:35, launcher pid 576, python child 45756, seed 4511\n"
                    "seed2 launched x, launcher pid 46312, python child 19256, seed 104511\n"
                    "driver launched x, pid 99\n")
    assert read_pids(path) == {"final": 45756, "seed2": 19256}
    assert read_pids(tmp_path / "none.txt") == {}


def test_the_ladder_applies_the_rungs_in_order_and_only_when_the_projection_passes_the_hard_stop(
        tmp_path, small_round_robin):
    driver = make_driver(tmp_path)
    driver.settings()["ablation_games"] = 200
    driver.status["rates"]["ablations"] = 0.001
    driver.check_ladder("ablations")
    assert driver.status["rungs"] == []
    driver.status["rates"] = {"round_robin": 10000.0, "ablations": 10000.0, "cross_inference": 10000.0}
    driver.check_ladder("round_robin")
    assert [r["name"] for r in driver.status["rungs"]] == ["drop_cross_variant_a", "ablations_100_games"]
    assert driver.settings()["cross_variant_a"] is False and driver.settings()["ablation_games"] == 100
    assert driver.settings()["round_robin_cut"] is False
    write_games(driver.games_path, 1, runners.round_robin_pairings())
    driver.check_ladder("round_robin")
    assert [r["rung"] for r in driver.status["rungs"]] == [1, 2, 3]
    assert driver.settings()["round_robin_cut"] is True
    assert all(r["reason"] and r["at"] for r in driver.status["rungs"])
    saved = json.loads((tmp_path / "out" / "status.json").read_text())
    assert [r["name"] for r in saved["rungs"]][-1] == "round_robin_prefix"


def test_the_round_robin_rung_is_not_used_after_the_round_robin(tmp_path, small_round_robin):
    driver = make_driver(tmp_path)
    driver.status["rates"] = {"round_robin": 10000.0, "ablations": 10000.0, "cross_inference": 10000.0}
    driver.check_ladder("cross_inference")
    assert [r["rung"] for r in driver.status["rungs"]] == [1, 2]
    assert driver.settings()["round_robin_cut"] is False


def test_the_wait_stage_uses_the_latest_checkpoints_when_both_runs_are_done(tmp_path):
    driver = make_driver(tmp_path)
    for run, last in (("final", 3), ("seed2", 2)):
        folder = driver.runs_dir / run
        folder.mkdir()
        for k in range(1, last + 1):
            (folder / f"it_{k}.pt").write_bytes(b"x")
        (folder / "done.json").write_text("{}")
    driver.stage_wait_training()
    assert driver.status["checkpoint"].endswith("it_3.pt") and driver.status["seed2_checkpoint"].endswith("it_2.pt")
    assert driver.status["rungs"] == [] and driver.settings()["cross_variant_a"] is True


def test_the_wait_stage_polls_until_the_marker_appears(tmp_path):
    clock = Clock()
    driver = make_driver(tmp_path, clock=clock, alive=lambda pid: True)
    (driver.runs_dir / "pids.txt").write_text("final launched x, launcher pid 1, python child 11\n"
                                              "seed2 launched x, launcher pid 2, python child 22\n")
    for run in ("final", "seed2"):
        (driver.runs_dir / run).mkdir()
        (driver.runs_dir / run / "it_1.pt").write_bytes(b"x")
    ticks = []

    def sleep(seconds):
        ticks.append(seconds)
        clock.sleep(seconds)
        if len(ticks) == 3:
            for run in ("final", "seed2"):
                (driver.runs_dir / run / "done.json").write_text("{}")

    driver.sleep = sleep
    driver.stage_wait_training()
    assert len(ticks) == 3 and driver.status["checkpoint"].endswith("it_1.pt")
    assert driver.status["state"] == "waiting"


def test_a_second_seed_that_has_not_finished_drops_variant_a_after_the_grace_period(tmp_path):
    clock = Clock()
    alive = {11: False, 22: True}
    driver = make_driver(tmp_path, clock=clock, alive=lambda pid: alive[pid])
    (driver.runs_dir / "pids.txt").write_text("final launched x, python child 11\nseed2 launched x, python child 22\n")
    for run in ("final", "seed2"):
        (driver.runs_dir / run).mkdir()
        (driver.runs_dir / run / "it_1.pt").write_bytes(b"x")
    (driver.runs_dir / "final" / "done.json").write_text("{}")
    driver.stage_wait_training()
    assert driver.status["seed2_checkpoint"] is None and driver.settings()["cross_variant_a"] is False
    assert [r["name"] for r in driver.status["rungs"]] == ["drop_cross_variant_a"]
    assert (clock() - START).total_seconds() >= run_all.SEED2_GRACE_SECONDS


def test_the_training_hard_stop_ends_the_wait_and_stops_only_the_recorded_processes(tmp_path):
    clock = Clock(datetime(2026, 12, 18, 9, 59, 0))
    killed = []
    driver = make_driver(tmp_path, clock=clock, alive=lambda pid: True, kill=killed.append)
    (driver.runs_dir / "pids.txt").write_text("final launched x, python child 11\nseed2 launched x, python child 22\n")
    for run in ("final", "seed2"):
        (driver.runs_dir / run).mkdir()
        (driver.runs_dir / run / "it_2.pt").write_bytes(b"x")
    driver.stage_wait_training()
    assert sorted(killed) == [11, 22]
    assert driver.status["checkpoint"].endswith("it_2.pt")


def test_the_wait_stage_stops_the_chain_when_no_checkpoint_exists(tmp_path):
    driver = make_driver(tmp_path)
    (driver.runs_dir / "final").mkdir()
    (driver.runs_dir / "final" / "done.json").write_text("{}")
    with pytest.raises(ChainStopped):
        driver.stage_wait_training()


def test_a_final_checkpoint_that_does_not_beat_random_stops_the_chain_with_a_clear_status(tmp_path, checkpoints):
    options = make_options(tmp_path, final_ckpt=checkpoints[0], seed2_ckpt=checkpoints[1])
    driver = make_driver(tmp_path, options=options, score_fn=lambda *a, **k: 0.5)
    assert driver.run() == 3
    saved = json.loads((tmp_path / "out" / "status.json").read_text())
    assert saved["state"] == "failed" and "G3 failed" in saved["last_error"] and "0.500" in saved["last_error"]
    assert saved["stage"] == "g3_check" and "round_robin" not in saved["finished"]
    assert not (tmp_path / "out" / "DONE").exists()


def test_a_dead_final_checkpoint_stops_the_chain_even_with_a_score_above_half(tmp_path, checkpoints):
    options = make_options(tmp_path, final_ckpt=checkpoints[0], seed2_ckpt=checkpoints[1])
    driver = make_driver(tmp_path, options=options, score_fn=lambda *a, **k: 0.9, live_fn=lambda path: DEAD)
    assert driver.run() == 3
    saved = json.loads((tmp_path / "out" / "status.json").read_text())
    assert saved["state"] == "failed" and "G3 failed" in saved["last_error"] and "dead" in saved["last_error"]
    assert saved["g3"]["final"]["alive"] is False and saved["g3"]["final"]["score"] == 0.9
    assert "round_robin" not in saved["finished"]


def test_a_dead_second_seed_only_drops_variant_a(tmp_path, checkpoints):
    options = make_options(tmp_path, final_ckpt=checkpoints[0], seed2_ckpt=checkpoints[1])
    live = {str(checkpoints[0]): LIVE, str(checkpoints[1]): DEAD}
    driver = make_driver(tmp_path, options=options, score_fn=lambda *a, **k: 0.9,
                         live_fn=lambda path: live[str(path)])
    driver.stage_wait_training()
    driver.stage_g3_check()
    assert driver.status["seed2_checkpoint"] is None and driver.settings()["cross_variant_a"] is False
    assert driver.status["g3"]["final"]["alive"] is True and driver.status["g3"]["seed2"]["alive"] is False


def test_the_real_liveness_check_reads_the_checkpoint(tmp_path, checkpoints):
    options = make_options(tmp_path, final_ckpt=checkpoints[0])
    driver = Driver(options, clock=Clock(), sleep=Clock().sleep, load=lambda: 12.0)
    stats = driver.checkpoint_liveness(checkpoints[0])
    assert set(stats) == {"value_std", "logit_std"} and stats["logit_std"] > 0


def test_a_second_seed_that_does_not_beat_random_only_drops_variant_a(tmp_path, checkpoints):
    options = make_options(tmp_path, final_ckpt=checkpoints[0], seed2_ckpt=checkpoints[1])
    scores = iter([0.8, 0.3])
    driver = make_driver(tmp_path, options=options, score_fn=lambda *a, **k: next(scores))
    driver.stage_wait_training()
    driver.stage_g3_check()
    assert driver.status["seed2_checkpoint"] is None and driver.settings()["cross_variant_a"] is False
    assert driver.status["g3"]["final"]["score"] == 0.8 and driver.status["g3"]["seed2"]["score"] == 0.3
    assert [r["name"] for r in driver.status["rungs"]] == ["drop_cross_variant_a"]


def test_a_stage_that_fails_is_retried_and_three_failures_stop_the_chain(tmp_path, checkpoints, monkeypatch):
    options = make_options(tmp_path, final_ckpt=checkpoints[0], seed2_ckpt=checkpoints[1])
    driver = make_driver(tmp_path, options=options, score_fn=lambda *a, **k: 0.9)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 2:
            raise RuntimeError("temporary")

    monkeypatch.setattr(driver, "stage_wait_training", flaky)
    driver.run_stage("wait_training")
    assert len(calls) == 2 and driver.status["last_error"] is None
    assert "wait_training" in driver.status["finished"]

    def broken():
        raise RuntimeError("permanent")

    monkeypatch.setattr(driver, "stage_g3_check", broken)
    with pytest.raises(ChainStopped):
        driver.run_stage("g3_check")
    assert "permanent" in driver.status["last_error"]


def run_chain(tmp_path, checkpoints, **kwargs):
    options = make_options(tmp_path, final_ckpt=checkpoints[0], seed2_ckpt=checkpoints[1], train_run="pilot")
    return make_driver(tmp_path, options=options, score_fn=lambda *a, **k: 0.9, **kwargs)


def test_every_stage_runs_once_and_the_chain_writes_done(tmp_path, checkpoints, small_round_robin):
    driver = run_chain(tmp_path, checkpoints)
    assert driver.run() == 0
    out = tmp_path / "out"
    saved = json.loads((out / "status.json").read_text())
    assert saved["state"] == "complete" and saved["stage"] == "done"
    assert list(saved["finished"]) == run_all.STAGES
    assert (out / "DONE").exists()
    rows = list(csv.DictReader(open(out / "results" / "games.csv")))
    pairings = {r["pairing"] for r in rows}
    assert {"random_vs_greedy", "value_only_vs_learned", "policy_only_vs_learned", "cross_e3_vs_learned",
            "cross_seed2_vs_learned"} <= pairings
    assert saved["strongest"] in ("ab_disc", "ab_square", "ab_mobility")
    assert (out / "results" / "elo.csv").exists()
    for name in ("round_robin", "ablations", "cross_inference", "elo", "timing"):
        assert (out / "report" / "tables" / f"{name}.tex").exists()
    for name in ("training_loss", "elo"):
        assert (out / "report" / "figures" / f"{name}.pdf").exists()
    assert saved["progress"]["round_robin"]["done"] == saved["progress"]["round_robin"]["planned"] == 12
    assert saved["progress"]["ablations"]["done"] == saved["progress"]["ablations"]["planned"] == 16
    assert saved["progress"]["cross_inference"]["done"] == saved["progress"]["cross_inference"]["planned"] == 8
    assert saved["success_criterion"]["strongest"] == saved["strongest"]
    for key in ("stage", "state", "started", "finished", "games_done", "games_planned", "eta", "rungs", "last_error",
                "updated", "restarts", "rates", "settings", "progress"):
        assert key in saved
    assert run_chain(tmp_path, checkpoints).run() == 0


def test_a_killed_chain_resumes_at_the_first_unfinished_stage_and_the_first_missing_game(
        tmp_path, checkpoints, small_round_robin, monkeypatch):
    original = runners.run_round_robin
    seen = []

    def crashing(out, checkpoint, openings, budget_s, on_game, stop):
        def wrapped(row, result):
            on_game(row, result)
            seen.append(1)
            if len(seen) == 4:
                raise KeyboardInterrupt

        return original(out, checkpoint, openings, budget_s, wrapped, stop)

    monkeypatch.setattr(runners, "run_round_robin", crashing)
    first = run_chain(tmp_path, checkpoints)
    assert first.run() == 130
    saved = json.loads((tmp_path / "out" / "status.json").read_text())
    assert saved["state"] == "stopped" and saved["stage"] == "round_robin"
    assert list(saved["finished"]) == ["wait_training", "g3_check"]
    assert len(list(csv.DictReader(open(tmp_path / "out" / "results" / "games.csv")))) == 4
    monkeypatch.setattr(runners, "run_round_robin", original)
    second = run_chain(tmp_path, checkpoints)
    assert second.status["restarts"] == 1
    assert second.run() == 0
    rows = list(csv.DictReader(open(tmp_path / "out" / "results" / "games.csv")))
    keys = [(r["pairing"], r["opening_id"], r["black"]) for r in rows]
    assert len(keys) == len(set(keys))
    assert sum(1 for r in rows if r["pairing"] in ("random_vs_greedy", "greedy_vs_learned", "random_vs_ab_disc")) == 12
    saved = json.loads((tmp_path / "out" / "status.json").read_text())
    assert saved["restarts"] == 1 and saved["state"] == "complete"


def test_the_hard_stop_ends_the_matches_at_an_opening_boundary_and_the_chain_still_finishes(
        tmp_path, checkpoints, small_round_robin, monkeypatch):
    driver = run_chain(tmp_path, checkpoints)
    path = driver.games_path

    def after_one_opening():
        return path.exists() and sum(1 for _ in open(path)) - 1 >= 6

    monkeypatch.setattr(driver, "must_stop_matches", after_one_opening)
    assert driver.run() == 0
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == 6 and {r["opening_id"] for r in rows} == {"0"}
    saved = json.loads((tmp_path / "out" / "status.json").read_text())
    assert saved["settings"]["round_robin_openings"] == 1 and saved["state"] == "complete"


def test_a_run_with_no_pid_but_fresh_output_is_still_treated_as_training(tmp_path):
    import os
    clock = Clock()
    driver = make_driver(tmp_path, clock=clock, alive=lambda pid: False)
    for run in ("final", "seed2"):
        (driver.runs_dir / run).mkdir()
        (driver.runs_dir / run / "it_1.pt").write_bytes(b"x")
        (driver.runs_dir / run / "train.err").write_text("log")
        os.utime(driver.runs_dir / run / "train.err", (clock().timestamp() - 60,) * 2)
        os.utime(driver.runs_dir / run / "it_1.pt", (clock().timestamp() - 60,) * 2)
    ticks = []

    def sleep(seconds):
        ticks.append(seconds)
        clock.sleep(seconds)
        if len(ticks) == 2:
            for run in ("final", "seed2"):
                (driver.runs_dir / run / "done.json").write_text("{}")

    driver.sleep = sleep
    driver.stage_wait_training()
    assert len(ticks) == 2


def test_a_cut_round_robin_stops_only_at_an_opening_boundary_of_the_learned_games(tmp_path, small_round_robin):
    driver = make_driver(tmp_path)
    hand = [p for p in runners.round_robin_pairings() if "learned" not in p]
    write_games(driver.games_path, 5, hand)
    learned = runners.learned_pairings()
    assert learned == [("greedy", "learned")]
    assert runners.completed_openings(driver.games_path, learned) == 0
    assert runners.partial_openings(driver.games_path, learned) == 0
    with open(driver.games_path, "a") as handle:
        handle.write(",".join(["greedy_vs_learned", "0", "greedy", "learned", "greedy"] + ["0"] * 13) + "\n")
    assert runners.partial_openings(driver.games_path, learned) == 1
    assert runners.completed_openings(driver.games_path, learned) == 0
    with open(driver.games_path, "a") as handle:
        handle.write(",".join(["greedy_vs_learned", "0", "learned", "greedy", "greedy"] + ["0"] * 13) + "\n")
    assert runners.partial_openings(driver.games_path, learned) == 0
    assert runners.completed_openings(driver.games_path, learned) == 1


def test_the_prefix_rung_waits_for_one_finished_opening_of_learned_games(tmp_path, small_round_robin):
    driver = make_driver(tmp_path)
    hand = [p for p in runners.round_robin_pairings() if "learned" not in p]
    write_games(driver.games_path, 5, hand)
    driver.status["rates"] = {"round_robin": 10000.0, "ablations": 10000.0, "cross_inference": 10000.0}
    driver.check_ladder("round_robin")
    assert [r["rung"] for r in driver.status["rungs"]] == [1, 2]
    write_games(driver.games_path, 1, runners.learned_pairings())
    driver.check_ladder("round_robin")
    assert [r["rung"] for r in driver.status["rungs"]] == [1, 2, 3]

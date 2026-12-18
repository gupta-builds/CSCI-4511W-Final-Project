import csv
import random

import pytest
import torch

import experiments.runners as runners
from config import AGENT_LABELS, BASE_SEED
from experiments.matches import GAME_COLUMNS
from experiments.runners import (build_agents, cross_pairings, e3_value, games_path, head_value, latest_checkpoint,
                                 main, played_count, played_keys, repair_games_csv, round_robin_pairings,
                                 run_ablations, run_cross_inference, run_round_robin)
from learning.network import OthelloNet, encode
from learning.puct import PuctAgent, PuctNode
from learning.train import save_checkpoint
from othello.board import Othello

GAME = Othello()
TINY = 0.002


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ckpt")
    torch.manual_seed(BASE_SEED)
    save_checkpoint(folder / "it_1.pt", OthelloNet(), 1)
    torch.manual_seed(BASE_SEED + 1)
    save_checkpoint(folder / "it_2.pt", OthelloNet(), 2)
    return folder


@pytest.fixture
def small_round_robin(monkeypatch):
    monkeypatch.setattr(runners, "round_robin_pairings",
                        lambda: [("random", "greedy"), ("greedy", "learned"), ("random", "ab_disc")])


def rows_of(path):
    return list(csv.DictReader(open(path)))


def test_the_round_robin_has_twenty_one_distinct_pairings_of_seven_agents():
    pairings = round_robin_pairings()
    assert len(pairings) == len(set(pairings)) == 21
    assert {name for pair in pairings for name in pair} == set(AGENT_LABELS)


def test_build_agents_names_match_the_label_keys_and_learned_runs_on_cpu(checkpoint):
    agents, net = build_agents(checkpoint / "it_1.pt")
    assert list(agents) == list(AGENT_LABELS)
    assert agents["learned"].device == "cpu"
    assert not net.training


def test_the_latest_checkpoint_is_the_highest_iteration_number(tmp_path):
    for k in (2, 10, 9):
        (tmp_path / f"it_{k}.pt").write_bytes(b"x")
    assert latest_checkpoint(tmp_path).name == "it_10.pt"
    assert latest_checkpoint(tmp_path / "missing") is None


def test_round_robin_is_opening_major_and_resumes_without_repeating_a_game(tmp_path, checkpoint,
                                                                                    small_round_robin):
    seen = []
    run_round_robin(tmp_path, checkpoint / "it_1.pt", openings=2, budget_s=TINY,
                    on_game=lambda row, result: seen.append(row["opening_id"]),
                    stop=lambda: len(seen) >= 6)
    first = rows_of(games_path(tmp_path))
    assert len(first) == 6 and {r["opening_id"] for r in first} == {"0"}
    assert list(first[0].keys()) == GAME_COLUMNS
    run_round_robin(tmp_path, checkpoint / "it_1.pt", openings=2, budget_s=TINY)
    rows = rows_of(games_path(tmp_path))
    assert len(rows) == 12
    keys = [(r["pairing"], r["opening_id"], r["black"]) for r in rows]
    assert len(keys) == len(set(keys))
    assert [r["opening_id"] for r in rows] == ["0"] * 6 + ["1"] * 6
    assert {r["device"] for r in rows} == {"cpu"}
    assert len(list(csv.reader(open(tmp_path / "openings.csv")))) == 101
    run_round_robin(tmp_path, checkpoint / "it_1.pt", openings=2, budget_s=TINY)
    assert len(rows_of(games_path(tmp_path))) == 12


def test_a_stop_flag_set_mid_opening_finishes_that_opening_first(tmp_path, checkpoint, small_round_robin):
    counter = []
    run_round_robin(tmp_path, checkpoint / "it_1.pt", openings=3, budget_s=TINY,
                    on_game=lambda row, result: counter.append(1), stop=lambda: len(counter) > 0)
    assert len(rows_of(games_path(tmp_path))) == 6


def test_a_partly_written_last_row_is_dropped_before_resuming(tmp_path, checkpoint, small_round_robin):
    run_round_robin(tmp_path, checkpoint / "it_1.pt", openings=1, budget_s=TINY, stop=lambda: False)
    path = games_path(tmp_path)
    whole = path.read_bytes()
    path.write_bytes(whole + b"random_vs_greedy,5,random,gre")
    assert repair_games_csv(path) == len(b"random_vs_greedy,5,random,gre")
    assert path.read_bytes() == whole
    assert repair_games_csv(path) == 0
    assert len(played_keys(path)) == 6
    assert played_count(path, [("random", "greedy")]) == 2


def test_ablations_play_four_pairings_and_take_the_strongest_from_the_games_file(tmp_path, checkpoint):
    path = games_path(tmp_path)
    header = ",".join(GAME_COLUMNS)
    lines = [header]
    for opening in range(6):
        for black, white in (("ab_disc", "random"), ("random", "ab_disc"), ("ab_mobility", "random"),
                             ("random", "ab_mobility")):
            winner = black if black != "random" else white
            lines.append(",".join([f"{black}_vs_{white}", str(opening), black, white, winner] + ["0"] * 13))
    path.write_text("\n".join(lines) + "\n")
    strongest = run_ablations(tmp_path, checkpoint / "it_1.pt", games=2, budget_s=TINY)
    assert strongest in ("ab_disc", "ab_mobility")
    new = [r for r in rows_of(path) if r["pairing"].startswith(("value_only", "policy_only"))]
    assert len(new) == 8
    assert {r["pairing"] for r in new} == {"value_only_vs_learned", f"value_only_vs_{strongest}",
                                          "policy_only_vs_learned", f"policy_only_vs_{strongest}"}
    assert {r["black"] for r in new if r["pairing"] == "value_only_vs_learned"} == {"value_only", "learned"}


def test_cross_inference_skips_variant_a_without_a_second_checkpoint(tmp_path, checkpoint):
    assert cross_pairings(False) == [("cross_e3", "learned")]
    run_cross_inference(tmp_path, checkpoint / "it_1.pt", None, games=2, budget_s=TINY)
    assert {r["pairing"] for r in rows_of(games_path(tmp_path))} == {"cross_e3_vs_learned"}
    other = tmp_path / "both"
    run_cross_inference(other, checkpoint / "it_1.pt", checkpoint / "it_2.pt", games=2, budget_s=TINY)
    rows = rows_of(games_path(other))
    assert {r["pairing"] for r in rows} == {"cross_e3_vs_learned", "cross_seed2_vs_learned"}
    assert len(rows) == 4


def test_value_functions_use_the_view_of_the_side_to_move(checkpoint):
    state = GAME.result(GAME.initial, GAME.actions(GAME.initial)[0])
    assert -1.0 <= e3_value(state) <= 1.0
    net = OthelloNet().eval()
    value = head_value(net)(state)
    with torch.inference_mode():
        expected = float(net(encode(state).unsqueeze(0))[1][0])
    assert value == pytest.approx(expected)


def test_the_replaced_value_is_what_the_search_backs_up(checkpoint):
    agents, net = build_agents(checkpoint / "it_1.pt")
    state = GAME.initial
    probe = PuctAgent(net, value_fn=lambda s: 0.25, name="probe")
    leaf_value = probe.expand(PuctNode(state), random.Random(1))
    assert leaf_value == pytest.approx(0.25 * state.to_move)


def test_main_runs_each_block_from_the_command_line_with_smoke_and_out(tmp_path, checkpoint, monkeypatch,
                                                                              small_round_robin):
    monkeypatch.setattr(runners, "SMOKE_OPENINGS", 1)
    ckpt = str(checkpoint / "it_1.pt")
    main(["round_robin", "--out", str(tmp_path), "--smoke", "--checkpoint", ckpt, "--budget", str(TINY)])
    assert len(rows_of(games_path(tmp_path))) == 6
    main(["ablations", "--out", str(tmp_path), "--smoke", "--checkpoint", ckpt, "--strongest", "ab_disc",
          "--budget", str(TINY)])
    main(["cross_inference", "--out", str(tmp_path), "--smoke", "--checkpoint", ckpt, "--seed2-checkpoint",
          str(checkpoint / "it_2.pt"), "--budget", str(TINY)])
    pairings = {r["pairing"] for r in rows_of(games_path(tmp_path))}
    assert "value_only_vs_ab_disc" in pairings and "cross_seed2_vs_learned" in pairings
    assert len(rows_of(games_path(tmp_path))) == 6 + 8 + 4

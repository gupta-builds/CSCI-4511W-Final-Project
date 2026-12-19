import csv
import logging

from agents.baselines import AlphaBetaAgent, GreedyAgent, RandomAgent
from agents.evaluations import disc_difference
from agents.mcts import MctsAgent
from config import BASE_SEED
from experiments.matches import GAME_COLUMNS, make_openings, play_match, run_block, save_openings
from othello.board import BLACK, WHITE, Othello

GAME = Othello()


def test_openings_are_distinct_legal_and_reproducible():
    openings = make_openings(100)
    assert len(openings) == len(set(openings)) == 100
    assert openings == make_openings(100)
    for opening in openings:
        state = GAME.initial
        for square in opening:
            assert square in GAME.actions(state)
            state = GAME.result(state, square)
        assert GAME.actions(state)


def test_save_openings_writes_one_row_per_opening(tmp_path):
    openings = make_openings(10)
    path = tmp_path / "openings.csv"
    save_openings(openings, path)
    rows = list(csv.reader(open(path)))
    assert rows[0][0] == "opening_id"
    assert len(rows) == 11
    assert [int(v) for v in rows[1][1:]] == list(openings[0])


def test_play_match_reaches_a_terminal_state_with_consistent_counts():
    opening = make_openings(1)[0]
    result = play_match(RandomAgent(), GreedyAgent(), opening, BLACK, 0.01, BASE_SEED)
    assert result["black"] == "random" and result["white"] == "greedy"
    assert result["placements"] == result["black_discs"] + result["white_discs"] - 4
    assert len(result["moves"]) == result["placements"] - len(opening)
    if result["black_discs"] > result["white_discs"]:
        assert result["winner"] == "random"
    elif result["black_discs"] < result["white_discs"]:
        assert result["winner"] == "greedy"
    else:
        assert result["winner"] == "draw"


def test_play_match_is_reproducible_for_fixed_seed():
    opening = make_openings(1)[0]
    first = play_match(RandomAgent(), RandomAgent(), opening, WHITE, 0.01, 99)
    second = play_match(RandomAgent(), RandomAgent(), opening, WHITE, 0.01, 99)
    assert [m["ply"] for m in first["moves"]] == [m["ply"] for m in second["moves"]]
    assert (first["black_discs"], first["white_discs"]) == (second["black_discs"], second["white_discs"])


def test_agent_stats_are_recorded():
    opening = make_openings(1)[0]
    result = play_match(MctsAgent(), AlphaBetaAgent(disc_difference, "ab_disc"), opening, BLACK, 0.02, 5)
    sims = [m["sims"] for m in result["moves"] if m["agent"] == "mcts"]
    depths = [m["depth"] for m in result["moves"] if m["agent"] == "ab_disc" and m["depth"] is not None]
    assert sims and all(s >= 1 for s in sims)
    assert depths and all(d >= 1 for d in depths)


def test_overruns_are_logged(caplog):
    class Slow:
        name = "slow"

        def choose(self, state, budget_s, rng):
            import time
            time.sleep(budget_s * 3)
            return GAME.actions(state)[0]

    opening = make_openings(1)[0]
    with caplog.at_level(logging.WARNING):
        result = play_match(Slow(), RandomAgent(), opening, BLACK, 0.001, 3)
    assert result["overruns"] >= 1
    assert any("overrun" in record.message for record in caplog.records)


def test_run_block_is_opening_major_and_writes_every_game(tmp_path):
    path = tmp_path / "games.csv"
    agents = {"random": RandomAgent(), "greedy": GreedyAgent()}
    openings = make_openings(3)
    seen = []
    run_block(agents, [("random", "greedy")], openings, 0.01, path=path,
              on_game=lambda row, result: seen.append(len(list(csv.reader(open(path)))) - 1))
    assert seen == [1, 2, 3, 4, 5, 6]
    rows = list(csv.DictReader(open(path)))
    assert list(rows[0].keys()) == GAME_COLUMNS
    assert [int(r["opening_id"]) for r in rows] == [0, 0, 1, 1, 2, 2]
    assert [r["black"] for r in rows[:2]] == ["random", "greedy"]
    for row in rows:
        assert row["pairing"] == "random_vs_greedy"
        assert row["device"] == "cpu"
        assert int(row["black_discs"]) + int(row["white_discs"]) >= 4


def test_run_block_sets_the_torch_threads(tmp_path):
    import torch
    from config import TORCH_THREADS
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(max(2, TORCH_THREADS + 1))
        run_block({"random": RandomAgent(), "greedy": GreedyAgent()}, [("random", "greedy")], make_openings(1), 0.01,
                  path=tmp_path / "g.csv")
        assert torch.get_num_threads() == TORCH_THREADS
    finally:
        torch.set_num_threads(original)


def test_garbage_collection_is_paused_during_a_choice_and_restored_after():
    import gc
    seen = []

    class Probe:
        name = "probe"

        def choose(self, state, budget_s, rng):
            seen.append(gc.isenabled())
            return GAME.actions(state)[0]

    assert gc.isenabled()
    play_match(Probe(), RandomAgent(), make_openings(1)[0], BLACK, 0.01, 3)
    assert seen and not any(seen)
    assert gc.isenabled()

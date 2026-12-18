import csv
import itertools
import random

import pytest

from config import BASE_SEED
from experiments.stats import (AGENTS, bootstrap_elo, elo_ratings, elo_table, interval, pair_scores, pairing_score,
                               read_games, strongest_handcrafted, write_elo)

LADDER = ["random", "greedy", "mcts", "ab_disc", "ab_square", "ab_mobility", "learned"]


def row(opening, black, white, winner):
    return {"opening_id": str(opening), "black": black, "white": white, "winner": winner}


def synthetic_games(win_probability, openings=40, seed=BASE_SEED):
    rng = random.Random(seed)
    rows = []
    for a, b in itertools.combinations(AGENTS, 2):
        for opening in range(openings):
            for black, white in ((a, b), (b, a)):
                p_a = win_probability(a, b)
                winner = a if rng.random() < p_a else b
                rows.append(row(opening, black, white, winner))
    return rows


def ladder_probability(a, b):
    gap = LADDER.index(a) - LADDER.index(b)
    return 1.0 / (1.0 + 10 ** (-gap * 150 / 400))


def test_an_agent_that_wins_every_game_scores_one_inside_the_unit_interval():
    rows = []
    for opening in range(20):
        rows.append(row(opening, "learned", "random", "learned"))
        rows.append(row(opening, "random", "learned", "learned"))
    result = pairing_score(rows, "learned", "random")
    assert result["score"] == 1.0
    assert 0.0 <= result["low"] <= result["high"] <= 1.0
    assert result["openings"] == 20
    assert pairing_score(rows, "random", "learned")["score"] == 0.0


def test_pair_score_is_the_mean_of_the_two_games_of_an_opening():
    rows = [row(0, "a", "b", "a"), row(0, "b", "a", "b"), row(1, "a", "b", "draw"), row(1, "b", "a", "a"),
            row(2, "a", "b", "b")]
    assert pair_scores(rows, "a", "b") == [0.5, 0.75]
    assert pair_scores(rows, "b", "a") == [0.5, 0.25]


def test_interval_uses_the_standard_deviation_over_the_square_root_of_the_count():
    scores = [0.0, 0.5, 1.0, 0.5]
    mean, low, high = interval(scores)
    assert mean == pytest.approx(0.5)
    half = 1.96 * 0.4082482905 / 2
    assert low == pytest.approx(0.5 - half) and high == pytest.approx(0.5 + half)
    assert interval([0.5]) == (0.5, 0.5, 0.5)


def test_elo_recovers_the_order_with_random_anchored_at_zero():
    rows = synthetic_games(ladder_probability)
    ratings = elo_ratings(rows)
    assert ratings["random"] == pytest.approx(0.0, abs=1e-9)
    ordered = sorted(AGENTS, key=lambda name: ratings[name])
    assert ordered == LADDER
    assert ratings["learned"] == pytest.approx(900, abs=150)


def test_two_equal_agents_get_equal_elo_and_draws_count_half():
    rows = []
    for opening in range(30):
        rows.append(row(opening, "random", "greedy", "draw"))
        rows.append(row(opening, "greedy", "random", "draw"))
    ratings = elo_ratings(rows, ["random", "greedy"])
    assert ratings["greedy"] == pytest.approx(0.0, abs=1.0)


def test_a_perfect_record_gives_a_finite_rating():
    rows = [row(o, "learned", "random", "learned") for o in range(10)]
    rows += [row(o, "random", "learned", "learned") for o in range(10)]
    ratings = elo_ratings(rows, ["random", "learned"])
    assert ratings["learned"] > 0 and ratings["learned"] < 5000


def test_the_bootstrap_repeats_exactly_with_the_base_seed():
    rows = synthetic_games(ladder_probability, openings=12)
    first = bootstrap_elo(rows, resamples=50, seed=BASE_SEED)
    second = bootstrap_elo(rows, resamples=50, seed=BASE_SEED)
    assert first == second
    other = bootstrap_elo(rows, resamples=50, seed=BASE_SEED + 1)
    assert other != first


def test_the_bootstrap_interval_contains_the_estimate_and_the_anchor_stays_at_zero():
    rows = synthetic_games(ladder_probability, openings=30)
    ratings = elo_ratings(rows)
    bounds = bootstrap_elo(rows, resamples=100)
    assert bounds["random"] == (0.0, 0.0)
    for name in AGENTS:
        low, high = bounds[name]
        assert low <= ratings[name] + 1e-6 and ratings[name] - 1e-6 <= high


def test_the_default_number_of_resamples_is_one_thousand():
    import experiments.stats as stats
    assert stats.RESAMPLES == 1000


def test_the_strongest_hand_crafted_agent_has_the_highest_elo_of_the_three():
    def probability(a, b):
        order = ["random", "greedy", "mcts", "ab_disc", "ab_mobility", "ab_square", "learned"]
        gap = order.index(a) - order.index(b)
        return 1.0 / (1.0 + 10 ** (-gap * 200 / 400))

    rows = synthetic_games(probability, openings=40)
    assert strongest_handcrafted(rows) == "ab_square"


def test_write_elo_round_trips_through_a_csv_file(tmp_path):
    rows = synthetic_games(ladder_probability, openings=6)
    path = tmp_path / "out" / "elo.csv"
    table = write_elo(rows, path, resamples=20)
    assert [entry["agent"] for entry in table] == AGENTS
    saved = list(csv.DictReader(open(path)))
    assert [r["agent"] for r in saved] == AGENTS
    assert float(saved[0]["elo"]) == 0.0
    assert all(float(r["ci_low"]) <= float(r["elo"]) + 0.01 for r in saved)
    assert elo_table(rows, resamples=20) == elo_table(rows, resamples=20)


def test_read_games_returns_one_dict_per_row(tmp_path):
    path = tmp_path / "games.csv"
    path.write_text("opening_id,black,white,winner\n0,a,b,a\n1,b,a,draw\n")
    rows = read_games(path)
    assert rows == [row(0, "a", "b", "a"), row(1, "b", "a", "draw")]

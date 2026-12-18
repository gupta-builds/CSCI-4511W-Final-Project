import random
from collections import Counter

import pytest

from agents.evaluations import (EVALUATIONS, SQUARE_WEIGHTS, WEIGHT_TOTAL, disc_difference, mobility_corners,
                                square_class, square_weights)
from config import BASE_SEED
from othello.board import BLACK, EMPTY, WHITE, Othello, State
from tests.support.helpers import make_board, random_game

GAME = Othello()


def sample_positions(count, seed=BASE_SEED):
    rng = random.Random(seed)
    found = []
    finals = []
    while len(found) < count:
        positions, final = random_game(rng)
        found.extend(positions)
        finals.append(final)
    return found[:count], finals


def test_values_stay_in_range():
    positions, _ = sample_positions(10000)
    for name, evaluate in EVALUATIONS.items():
        for board, player in positions:
            value = evaluate(State(board, player), player)
            assert -1.0 <= value <= 1.0, name


def test_antisymmetry():
    positions, _ = sample_positions(10000)
    for name, evaluate in EVALUATIONS.items():
        for board, player in positions:
            state = State(board, player)
            assert evaluate(state, BLACK) == pytest.approx(-evaluate(state, WHITE)), name


def test_terminal_states_return_the_utility():
    _, finals = sample_positions(3000)
    assert finals
    for name, evaluate in EVALUATIONS.items():
        for final in finals:
            assert GAME.terminal_test(final)
            for player in (BLACK, WHITE):
                assert evaluate(final, player) == GAME.utility(final, player), name


def test_square_classes_add_up():
    counts = Counter(square_class(s) for s in range(36))
    assert counts == {"corner": 4, "c_square": 8, "x_square": 4, "edge": 8, "interior": 12}
    assert sum(counts.values()) == 36
    assert len(SQUARE_WEIGHTS) == 36
    assert WEIGHT_TOTAL == 4 * 20 + 8 * 5 + 4 * 8 + 8 * 3 + 12 * 1


def test_hand_checked_values_after_first_move():
    state = GAME.result(GAME.initial, 8)
    assert state.board.count(BLACK) == 4 and state.board.count(WHITE) == 1
    assert disc_difference(state, BLACK) == pytest.approx(3 / 36)
    assert square_weights(state, BLACK) == pytest.approx(3 / 188)
    assert mobility_corners(state, BLACK) == pytest.approx(0.0)


def test_start_position_is_balanced():
    for evaluate in EVALUATIONS.values():
        assert evaluate(GAME.initial, BLACK) == 0.0


def test_mobility_and_corner_hand_check():
    board = make_board(["XO....",
                        "......",
                        "......",
                        "......",
                        "......",
                        "......"])
    state = State(board, BLACK)
    assert mobility_corners(state, BLACK) == pytest.approx(0.5 * 1 / 1 + 0.5 * 1 / 4)
    assert mobility_corners(state, WHITE) == pytest.approx(-(0.5 + 0.125))
    assert board.count(EMPTY) == 34

import random

import pytest

from config import BASE_SEED
from othello.board import (BLACK, EMPTY, SQUARES, WHITE, IllegalMove, Othello, State, apply_move,
                           disc_counts, flips, legal_moves)
from tests import reference_othello as ref

GAME = Othello()

FEINSTEIN_GAME_A = ("d3 c5 d6 e3 f5 f4 e2 d2 c2 e6 e7 g5 c4 c3 g4 g3 f3 c7 b5 d7 b7 b3 c6 b6 f7 f6 "
                    "b4 b2 g6 g7 f2 g2").split()


def make_board(rows):
    cells = {"X": BLACK, "O": WHITE, ".": EMPTY}
    return tuple(cells[ch] for row in rows for ch in row)


def label_to_square(label):
    col = ord(label[0]) - ord("b")
    row = int(label[1]) - 2
    return 6 * row + col


def random_game(rng):
    state = GAME.initial
    positions = []
    while True:
        moves = GAME.actions(state)
        if not moves:
            return positions, state
        positions.append((state.board, state.to_move))
        state = GAME.result(state, rng.choice(moves))


def test_t1_start_has_four_legal_moves():
    moves = legal_moves(GAME.initial.board, BLACK)
    assert moves == [8, 13, 22, 27]
    assert label_to_square("d3") in moves
    assert GAME.actions(GAME.initial) == moves


def test_t2_flips_in_one_direction():
    board = make_board(["......",
                        "......",
                        "XO....",
                        "......",
                        "......",
                        "......"])
    assert flips(board, BLACK, 14) == [13]
    after = apply_move(board, BLACK, 14)
    expected = make_board(["......",
                           "......",
                           "XXX...",
                           "......",
                           "......",
                           "......"])
    assert after == expected


def test_t3_flips_in_several_directions():
    board = make_board(["..X...",
                        "..O...",
                        "XO....",
                        "......",
                        "......",
                        "......"])
    assert sorted(flips(board, BLACK, 14)) == [8, 13]
    after = apply_move(board, BLACK, 14)
    expected = make_board(["..X...",
                           "..X...",
                           "XXX...",
                           "......",
                           "......",
                           "......"])
    assert after == expected


def test_t4_forfeit():
    board = make_board(["XO....",
                        "......",
                        "......",
                        "......",
                        "......",
                        "XO...."])
    assert legal_moves(board, WHITE) == []
    assert legal_moves(board, BLACK) == [2, 32]
    state = State(board, BLACK)
    after = GAME.result(state, 2)
    assert legal_moves(after.board, WHITE) == []
    assert after.to_move == BLACK
    assert not GAME.terminal_test(after)
    assert GAME.actions(after) == [32]
    normal = GAME.result(GAME.initial, 8)
    assert normal.to_move == WHITE


def test_t5_terminal():
    black_win = State(make_board(["XXXXXX"] * 6), WHITE)
    draw = State(make_board(["XXXXXX"] * 3 + ["OOOOOO"] * 3), BLACK)
    white_win = State(make_board(["XXXXXX"] * 2 + ["XXXXOO"] + ["OOOOOO"] * 3), BLACK)
    lone = State(make_board(["X.....", "......", "......", "......", "......", "......"]), WHITE)
    for state in (black_win, draw, white_win, lone):
        assert GAME.terminal_test(state)
        assert GAME.actions(state) == []
    assert GAME.utility(black_win, BLACK) == 1
    assert GAME.utility(black_win, WHITE) == -1
    assert GAME.utility(draw, BLACK) == 0
    assert GAME.utility(draw, WHITE) == 0
    assert disc_counts(white_win.board) == (16, 20)
    assert GAME.utility(white_win, WHITE) == 1
    assert GAME.utility(white_win, BLACK) == -1
    assert GAME.utility(lone, BLACK) == 1
    assert not GAME.terminal_test(GAME.initial)


def test_t6_illegal_move():
    with pytest.raises(IllegalMove):
        GAME.result(GAME.initial, 14)
    with pytest.raises(IllegalMove):
        GAME.result(GAME.initial, 0)
    with pytest.raises(IllegalMove):
        apply_move(GAME.initial.board, BLACK, 0)
    assert GAME.initial.board[0] == EMPTY


def test_t7_feinstein_replay():
    assert len(FEINSTEIN_GAME_A) == 32
    state = GAME.initial
    forfeits = []
    for index, label in enumerate(FEINSTEIN_GAME_A):
        mover = state.to_move
        state = GAME.result(state, label_to_square(label))
        if state.to_move == mover and index < len(FEINSTEIN_GAME_A) - 1:
            forfeits.append(index + 1)
    assert forfeits == [30]
    assert GAME.terminal_test(state)
    black, white = disc_counts(state.board)
    assert (black, white) == (16, 20)
    assert black + white == SQUARES
    assert GAME.utility(state, WHITE) == 1


def test_t8_invariants_random_games():
    rng = random.Random(BASE_SEED)
    for _ in range(10000):
        state = GAME.initial
        plies = 0
        while True:
            moves = GAME.actions(state)
            if not moves:
                break
            square = rng.choice(moves)
            mover = state.to_move
            flipped = flips(state.board, mover, square)
            after = GAME.result(state, square)
            changed = [i for i in range(SQUARES) if state.board[i] != after.board[i]]
            assert sorted(changed) == sorted(flipped + [square])
            assert after.board[square] == mover
            assert all(after.board[i] == mover for i in flipped)
            assert sum(1 for v in after.board if v != EMPTY) == sum(1 for v in state.board if v != EMPTY) + 1
            plies += 1 if after.to_move != mover else 2
            assert plies <= 60
            state = after
        assert sum(disc_counts(state.board)) <= SQUARES
        assert GAME.terminal_test(state)


def agreement_count(positions_wanted=10000, seed=BASE_SEED):
    rng = random.Random(seed)
    pool = []
    while len(pool) < positions_wanted * 2:
        positions, _ = random_game(rng)
        pool.extend(positions)
    chosen = rng.sample(pool, positions_wanted)
    agreed = 0
    for board, player in chosen:
        ok = True
        for side in (player, -player):
            mine = legal_moves(board, side)
            theirs = ref.legal_squares(board, side)
            if mine != theirs:
                ok = False
                break
            for square in mine:
                if apply_move(board, side, square) != ref.result_board(board, side, square):
                    ok = False
                    break
            if not ok:
                break
        agreed += ok
    return agreed, positions_wanted


def test_t9_matches_reference_implementation():
    agreed, total = agreement_count()
    assert agreed == total == 10000

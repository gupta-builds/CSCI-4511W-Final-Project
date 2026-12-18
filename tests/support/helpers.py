import itertools
import random

from config import BASE_SEED
from experiments.stats import AGENTS
from othello.board import BLACK, EMPTY, WHITE, Othello, State

GAME = Othello()

LADDER = ["random", "greedy", "mcts", "ab_disc", "ab_square", "ab_mobility", "learned"]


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


def random_states(count, seed=BASE_SEED):
    rng = random.Random(seed)
    states = []
    while len(states) < count:
        positions, _ = random_game(rng)
        states.extend(State(b, p) for b, p in positions)
    return states[:count]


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

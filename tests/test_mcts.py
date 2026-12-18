import math
import random

import pytest

from agents.mcts import MctsAgent, Node, ucb1
from config import BASE_SEED
from othello.board import BLACK, WHITE, Othello, State
from tests.support.helpers import make_board, random_game

GAME = Othello()

CLEAR_BEST = ((-1, -1, -1, -1, 1, 1, 0, 1, 1, -1, 1, 1, 0, 1, 1, -1, 1, -1, 1, 0, 1, -1, -1, 0, 0, 1, -1,
               -1, -1, -1, 0, -1, 1, 1, 1, 1), BLACK)


def test_ucb1_matches_the_worked_discussion_example():
    assert ucb1(0, 4, 7, math.sqrt(2)) == pytest.approx(0.986, abs=0.001)
    assert ucb1(2, 3, 7, math.sqrt(2)) == pytest.approx(1.806, abs=0.001)


def test_selection_prefers_the_higher_ucb_child():
    root = Node(GAME.initial)
    root.visits = 7
    root.untried = []
    first = Node(GAME.result(GAME.initial, 8), parent=root, move=8, mover=BLACK)
    second = Node(GAME.result(GAME.initial, 13), parent=root, move=13, mover=BLACK)
    first.visits, first.wins = 4, 0
    second.visits, second.wins = 3, 2
    root.children = {8: first, 13: second}
    assert MctsAgent().select(root) is second


def test_backpropagation_does_not_flip_across_a_forfeit():
    board = make_board(["XO....",
                        "......",
                        "......",
                        "......",
                        "......",
                        "XO...."])
    root = Node(State(board, BLACK))
    child = Node(GAME.result(root.state, 2), parent=root, move=2, mover=BLACK)
    assert child.state.to_move == BLACK
    grandchild = Node(GAME.result(child.state, 32), parent=child, move=32, mover=BLACK)
    agent = MctsAgent()
    agent.backpropagate(grandchild, 1)
    assert (root.visits, child.visits, grandchild.visits) == (1, 1, 1)
    assert (child.wins, grandchild.wins) == (1.0, 1.0)
    agent.backpropagate(grandchild, -1)
    assert (child.wins, grandchild.wins) == (1.0, 1.0)
    agent.backpropagate(grandchild, 0)
    assert (child.wins, grandchild.wins) == (1.5, 1.5)


def test_backpropagation_alternates_with_players():
    root = Node(GAME.initial)
    child = Node(GAME.result(GAME.initial, 8), parent=root, move=8, mover=BLACK)
    reply_move = GAME.actions(child.state)[0]
    reply = Node(GAME.result(child.state, reply_move), parent=child, move=reply_move, mover=WHITE)
    MctsAgent().backpropagate(reply, 1)
    assert reply.wins == 0.0
    assert child.wins == 1.0


def test_visit_counts_add_up_to_the_iterations():
    agent = MctsAgent(max_iters=300)
    agent.choose(GAME.initial, 60.0, random.Random(BASE_SEED))
    assert agent.root.visits == 300
    assert sum(child.visits for child in agent.root.children.values()) == 300
    assert agent.last_stats["sims"] == 300


def test_clearly_best_move_is_returned():
    board, player = CLEAR_BEST
    agent = MctsAgent(max_iters=3000)
    assert agent.choose(State(board, player), 60.0, random.Random(BASE_SEED)) == 23


def test_returns_a_legal_square_on_random_positions():
    rng = random.Random(BASE_SEED)
    agent = MctsAgent()
    for _ in range(20):
        positions, _ = random_game(rng)
        board, player = positions[rng.randrange(len(positions))]
        state = State(board, player)
        assert agent.choose(state, 0.01, rng) in GAME.actions(state)
        assert agent.last_stats["sims"] >= 1

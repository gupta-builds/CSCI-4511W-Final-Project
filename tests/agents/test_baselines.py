import math
import random

from agents.baselines import (AlphaBetaAgent, GreedyAgent, RandomAgent, SearchStats, alpha_beta_value,
                              search_root)
from agents.evaluations import EVALUATIONS, disc_difference
from config import BASE_SEED
from othello.board import BLACK, WHITE, Othello, State
from tests.support.helpers import random_game

GAME = Othello()


class TreeNode:
    def __init__(self, to_move, children=None, value=None):
        self.to_move = to_move
        self.children = children or []
        self.value = value


class TreeGame:
    def actions(self, state):
        return list(range(len(state.children)))

    def result(self, state, move):
        return state.children[move]


def leaf(value):
    return TreeNode(BLACK, value=value)


def tree_value(state, root_player):
    return state.value


def minimax_tree(node):
    if not node.children:
        return node.value
    values = [minimax_tree(child) for child in node.children]
    return max(values) if node.to_move == BLACK else min(values)


def exercise_one():
    return TreeNode(BLACK, [
        TreeNode(WHITE, [leaf(3), leaf(2), leaf(8)]),
        TreeNode(WHITE, [leaf(10), leaf(-2)]),
        TreeNode(WHITE, [leaf(-1), leaf(-3), leaf(12)]),
    ])


def exercise_two():
    return TreeNode(BLACK, [
        TreeNode(WHITE, [leaf(3), leaf(2), leaf(8)]),
        TreeNode(WHITE, [
            TreeNode(BLACK, [leaf(10), leaf(5)]),
            TreeNode(BLACK, [leaf(11), leaf(-3)]),
        ]),
        TreeNode(WHITE, [leaf(-1), leaf(-3), leaf(12)]),
    ])


def exhaustive_value(state):
    if not GAME.actions(state):
        return GAME.utility(state, BLACK)
    values = [exhaustive_value(GAME.result(state, m)) for m in GAME.actions(state)]
    return max(values) if state.to_move == BLACK else min(values)


FORFEIT_POSITIONS = [
    ((-1, 1, 1, 0, 0, 0, -1, 1, 0, 1, 0, -1, 0, 1, 1, 1, 1, 1, 0, 1, 1, -1, 1, -1, 1, 1, -1, 1, -1, -1, -1,
      -1, -1, -1, -1, -1), WHITE),
    ((0, -1, 0, -1, -1, -1, 1, 1, 1, 1, -1, 0, -1, -1, 1, -1, 1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1, -1, 1,
      -1, -1, 0, -1, 0, 0, 0), WHITE),
    ((-1, -1, -1, -1, 0, -1, 1, 1, 1, 1, -1, 0, -1, 1, 1, 1, 1, 0, 0, -1, -1, 1, -1, 0, -1, -1, 1, 1, -1, -1,
      -1, 1, 1, 1, 0, 0), WHITE),
]

FORCED_WIN = ((-1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, 0, -1, -1, -1, 1, -1, 1, -1, -1, 1, 1, -1, 1, -1, 1,
               1, -1, 1, 1, 1, 1, 1, 1, 1, 1), BLACK)


def test_minimax_exercises_one_and_three():
    tree = exercise_one()
    assert minimax_tree(tree) == 2
    stats = SearchStats()
    move, value = search_root(TreeGame(), tree, 10, tree_value, stats)
    assert (move, value) == (0, 2)
    assert stats.leaves == 6


def test_minimax_exercises_two_and_four():
    tree = exercise_two()
    assert minimax_tree(tree) == 10
    stats = SearchStats()
    move, value = search_root(TreeGame(), tree, 10, tree_value, stats)
    assert (move, value) == (1, 10)
    assert stats.leaves == 7


def test_alpha_beta_value_with_a_full_window_matches_minimax():
    for tree in (exercise_one(), exercise_two()):
        stats = SearchStats()
        value = alpha_beta_value(TreeGame(), tree, 10, -math.inf, math.inf, BLACK, tree_value, stats)
        assert value == minimax_tree(tree)


def test_depth_one_alpha_beta_with_the_disc_evaluation_plays_the_greedy_move():
    rng = random.Random(BASE_SEED)
    agent = AlphaBetaAgent(disc_difference, "ab_disc", max_depth=1)
    greedy = GreedyAgent()
    checked = 0
    while checked < 50:
        positions, _ = random_game(rng)
        board, player = positions[rng.randrange(len(positions))]
        state = State(board, player)
        if len(GAME.actions(state)) < 2:
            continue
        assert agent.choose(state, 1.0, rng) == greedy.choose(state, 1.0, rng)
        checked += 1


def test_forced_win_is_found_at_depth_two():
    board, player = FORCED_WIN
    state = State(board, player)
    stats = SearchStats()
    move, value = search_root(GAME, state, 2, EVALUATIONS["E1"], stats)
    assert move == 11
    assert value == 1.0
    agent = AlphaBetaAgent(EVALUATIONS["E1"], "ab_disc", max_depth=2)
    assert agent.choose(state, 5.0, random.Random(BASE_SEED)) == 11


def test_value_matches_exhaustive_minimax_across_forfeits():
    forfeit_seen = False
    for board, player in FORFEIT_POSITIONS:
        state = State(board, player)
        expected = exhaustive_value(state) * player
        stats = SearchStats()
        move, value = search_root(GAME, state, 20, EVALUATIONS["E1"], stats)
        assert not stats.cut
        assert value == expected
        for m in GAME.actions(state):
            child = GAME.result(state, m)
            stack = [child]
            while stack:
                node = stack.pop()
                for reply in GAME.actions(node):
                    nxt = GAME.result(node, reply)
                    if nxt.to_move == node.to_move and GAME.actions(nxt):
                        forfeit_seen = True
                    stack.append(nxt)
        agent = AlphaBetaAgent(EVALUATIONS["E1"], "ab_disc")
        chosen = agent.choose(state, 10.0, random.Random(BASE_SEED))
        assert exhaustive_value(GAME.result(state, chosen)) * player == expected
    assert forfeit_seen


def test_agents_return_legal_squares():
    rng = random.Random(BASE_SEED)
    agents = [RandomAgent(), GreedyAgent()] + [AlphaBetaAgent(f, n) for n, f in
                                              zip(("ab_disc", "ab_square", "ab_mobility"), EVALUATIONS.values())]
    for _ in range(10):
        positions, _ = random_game(rng)
        board, player = positions[rng.randrange(len(positions))]
        state = State(board, player)
        for agent in agents:
            assert agent.choose(state, 0.01, rng) in GAME.actions(state)


def test_iterative_deepening_stops_at_the_depth_limit_and_counts_nodes():
    agent = AlphaBetaAgent(EVALUATIONS["E1"], "ab_disc", max_depth=3)
    move = agent.choose(GAME.initial, 30.0, random.Random(BASE_SEED))
    assert move in GAME.actions(GAME.initial)
    assert agent.last_stats["depth"] == 3
    assert agent.last_stats["nodes"] > len(GAME.actions(GAME.initial))


def test_a_tiny_budget_still_returns_a_legal_move_from_a_finished_depth():
    agent = AlphaBetaAgent(EVALUATIONS["E1"], "ab_disc")
    move = agent.choose(GAME.initial, 0.0, random.Random(BASE_SEED))
    assert move in GAME.actions(GAME.initial)
    assert agent.last_stats["depth"] == 1

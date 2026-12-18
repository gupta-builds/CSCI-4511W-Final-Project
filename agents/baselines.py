import math
import time

from othello.board import BLACK, WHITE, Othello, apply_move, legal_moves

GAME = Othello()


class SearchTimeout(Exception):
    """Raised inside the search when the time deadline passes."""


class SearchStats:
    """Counts nodes and leaves in one search and flags a cut by the depth limit or deadline."""
    def __init__(self):
        self.nodes = 0
        self.leaves = 0
        self.cut = False


def alpha_beta_value(game, state, depth, alpha, beta, root_player, evaluate, stats, deadline=None):
    """Return the alpha-beta minimax value of a state for root_player at the given depth."""
    moves = game.actions(state)
    if not moves or depth == 0:
        stats.leaves += 1
        if moves:
            stats.cut = True
        return evaluate(state, root_player)
    stats.nodes += 1
    if deadline is not None and time.perf_counter() > deadline:
        raise SearchTimeout
    if state.to_move == root_player:
        value = -math.inf
        for move in moves:
            child = alpha_beta_value(game, game.result(state, move), depth - 1, alpha, beta,
                                     root_player, evaluate, stats, deadline)
            value = max(value, child)
            if value >= beta:
                return value
            alpha = max(alpha, value)
        return value
    value = math.inf
    for move in moves:
        child = alpha_beta_value(game, game.result(state, move), depth - 1, alpha, beta,
                                 root_player, evaluate, stats, deadline)
        value = min(value, child)
        if value <= alpha:
            return value
        beta = min(beta, value)
    return value


def search_root(game, state, depth, evaluate, stats, deadline=None, first=None):
    """Return the best root move and its value, searching the given first move before others."""
    root_player = state.to_move
    moves = list(game.actions(state))
    if first in moves:
        moves.remove(first)
        moves.insert(0, first)
    alpha = -math.inf
    best = None
    for move in moves:
        value = alpha_beta_value(game, game.result(state, move), depth - 1, alpha, math.inf,
                                 root_player, evaluate, stats, deadline)
        if best is None or value > alpha:
            alpha = value
            best = move
    return best, alpha


class RandomAgent:
    """Agent that plays a uniformly random legal move."""
    name = "random"

    def __init__(self):
        self.last_stats = {}

    def choose(self, state, budget_s, rng):
        """Return a random legal move for the side to move."""
        return rng.choice(legal_moves(state.board, state.to_move))


class GreedyAgent:
    """Agent that picks the move giving the largest disc lead after one move."""
    name = "greedy"

    def __init__(self):
        self.last_stats = {}

    def choose(self, state, budget_s, rng):
        """Return the move that leaves the mover with the largest disc lead."""
        player = state.to_move
        best_move = None
        best_score = None
        for move in legal_moves(state.board, player):
            board = apply_move(state.board, player, move)
            score = player * (board.count(BLACK) - board.count(WHITE))
            if best_score is None or score > best_score:
                best_score = score
                best_move = move
        return best_move


class AlphaBetaAgent:
    """Agent that searches with alpha-beta and a given evaluation under a time budget."""
    def __init__(self, evaluate, name, max_depth=None):
        self.evaluate = evaluate
        self.name = name
        self.max_depth = max_depth
        self.last_stats = {}

    def choose(self, state, budget_s, rng):
        """Return the best move from the deepest search that finished within the time budget."""
        start = time.perf_counter()
        deadline = start + budget_s
        moves = GAME.actions(state)
        stats = SearchStats()
        if len(moves) == 1:
            self.last_stats = {"depth": None, "nodes": 0}
            return moves[0]
        best = moves[0]
        reached = 0
        depth = 1
        # Iterative deepening keeps the last finished depth, so a timeout still leaves a move to play.
        while self.max_depth is None or depth <= self.max_depth:
            stats.cut = False
            try:
                move, _ = search_root(GAME, state, depth, self.evaluate, stats,
                                      deadline if depth > 1 else None, best)
            except SearchTimeout:
                break
            best = move
            reached = depth
            if not stats.cut:
                break
            depth += 1
        self.last_stats = {"depth": reached, "nodes": stats.nodes}
        return best

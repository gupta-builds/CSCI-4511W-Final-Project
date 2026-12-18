import math
import time

from config import UCB_C
from othello.board import BLACK, WHITE, Othello, apply_move, has_move, legal_moves

GAME = Othello()


def ucb1(wins, visits, parent_visits, c=UCB_C):
    return wins / visits + c * math.sqrt(math.log(parent_visits) / visits)


class Node:
    def __init__(self, state, parent=None, move=None, mover=None):
        self.state = state
        self.parent = parent
        self.move = move
        self.mover = mover
        self.children = {}
        self.untried = legal_moves(state.board, state.to_move)
        self.visits = 0
        self.wins = 0.0


def random_playout(board, player, rng):
    while True:
        moves = legal_moves(board, player)
        if not moves:
            if not has_move(board, -player):
                break
            player = -player
            continue
        board = apply_move(board, player, rng.choice(moves))
        player = -player
    return (board.count(BLACK) > board.count(WHITE)) - (board.count(BLACK) < board.count(WHITE))


class MctsAgent:
    name = "mcts"

    def __init__(self, c=UCB_C, max_iters=None):
        self.c = c
        self.max_iters = max_iters
        self.last_stats = {}
        self.root = None

    def select(self, node):
        while not node.untried and node.children:
            node = max(node.children.values(),
                       key=lambda child: (ucb1(child.wins, child.visits, node.visits, self.c), -child.move))
        return node

    def expand(self, node, rng):
        if not node.untried:
            return node
        move = node.untried.pop(rng.randrange(len(node.untried)))
        child = Node(GAME.result(node.state, move), parent=node, move=move, mover=node.state.to_move)
        node.children[move] = child
        return child

    def backpropagate(self, node, outcome):
        while node is not None:
            node.visits += 1
            if node.mover is not None:
                node.wins += 0.5 + 0.5 * outcome * node.mover
            node = node.parent

    def choose(self, state, budget_s, rng):
        deadline = time.perf_counter() + budget_s
        root = Node(state)
        iterations = 0
        while True:
            leaf = self.select(root)
            child = self.expand(leaf, rng)
            outcome = random_playout(child.state.board, child.state.to_move, rng)
            self.backpropagate(child, outcome)
            iterations += 1
            if self.max_iters is not None and iterations >= self.max_iters:
                break
            if time.perf_counter() >= deadline:
                break
        self.root = root
        self.last_stats = {"sims": iterations}
        best = max(root.children.values(), key=lambda child: (child.visits, -child.move))
        return best.move

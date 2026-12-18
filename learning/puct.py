import csv
import math
import random
import time

import numpy as np
import torch

from agents.mcts import random_playout
from config import BASE_SEED, BUDGET_S, C_PUCT, CHANNELS, BLOCKS, MAX_SIMS, TIMING_CSV
from learning.network import OthelloNet, encode, masked_policy
from othello.board import Othello, legal_moves

GAME = Othello()


class PuctNode:
    """Search-tree node for one position, holding visit counts, win totals and child nodes."""
    __slots__ = ("state", "parent", "move", "mover", "prior", "visits", "wins", "children", "child_visits")

    def __init__(self, state, parent=None, move=None, mover=None, prior=0.0):
        self.state = state
        self.parent = parent
        self.move = move
        self.mover = mover
        self.prior = prior
        self.visits = 0
        self.wins = 0.0
        self.children = {}
        self.child_visits = 0


class PuctAgent:
    """Search agent that picks Othello moves with PUCT tree search."""
    name = "learned"

    def __init__(self, net, c_puct=C_PUCT, max_sims=MAX_SIMS, priors="network", leaf_value="network",
                 value_fn=None, name=None):
        assert priors in ("network", "uniform")
        assert leaf_value in ("network", "random_playout")
        self.net = net
        self.c_puct = c_puct
        self.max_sims = max_sims
        self.priors = priors
        self.leaf_value = leaf_value
        self.value_fn = value_fn
        self.device = next(net.parameters()).device.type if net is not None else "cpu"
        if name is not None:
            self.name = name
        self.last_stats = {}
        self.root = None
        self.evals = 0

    def needs_network(self):
        """Return True when a search needs a network call for priors or for the leaf value."""
        return self.priors == "network" or (self.leaf_value == "network" and self.value_fn is None)

    def evaluate(self, state, moves):
        """Return masked move priors and a network value for a state, None where unused."""
        policy = None
        value = None
        if self.net is not None and self.needs_network():
            self.evals += 1
            planes = encode(state).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                logits, values = self.net(planes)
            if self.priors == "network":
                policy = masked_policy(logits[0], moves).tolist()
            value = float(values[0])
        return policy, value

    def expand(self, node, rng):
        """Add child nodes for legal moves, or score a finished game, and return the leaf value."""
        state = node.state
        moves = legal_moves(state.board, state.to_move)
        if not moves:
            board = state.board
            return (board.count(1) > board.count(-1)) - (board.count(1) < board.count(-1))
        policy, net_value = self.evaluate(state, moves)
        for move in moves:
            prior = policy[move] if self.priors == "network" else 1.0 / len(moves)
            node.children[move] = PuctNode(GAME.result(state, move), parent=node, move=move,
                                           mover=state.to_move, prior=prior)
        if self.leaf_value == "random_playout":
            return random_playout(state.board, state.to_move, rng)
        if self.value_fn is not None:
            return self.value_fn(state) * state.to_move
        return net_value * state.to_move

    def select_child(self, node):
        """Return the child with the highest value plus prior-weighted exploration score."""
        scale = self.c_puct * math.sqrt(node.child_visits)
        best = None
        best_key = None
        for child in node.children.values():
            q = child.wins / child.visits if child.visits else 0.0
            # The prior-weighted bonus steers search toward moves the network rates highly, and
            # it shrinks as a move gains visits.
            key = (q + scale * child.prior / (1 + child.visits), child.prior, -child.move)
            if best_key is None or key > best_key:
                best_key = key
                best = child
        return best

    def backup(self, node, black_value):
        """Add the Black-view value to each node on the path, signed for the player who moved into it."""
        while node is not None:
            node.visits += 1
            if node.mover is not None:
                node.wins += black_value * node.mover
            if node.parent is not None:
                node.parent.child_visits += 1
            node = node.parent

    def simulate(self, root, rng):
        """Descend to a leaf by PUCT selection, expand it, and back up its value."""
        node = root
        while node.children:
            node = self.select_child(node)
        self.backup(node, self.expand(node, rng))

    def search(self, state, rng, budget_s=None, max_sims=None, noise=None):
        """Run PUCT simulations from a state, with optional root noise, and return the root node."""
        root = PuctNode(state)
        self.evals = 0
        self.expand(root, rng)
        if noise is not None:
            alpha, fraction = noise
            # Root noise forces some exploration at the root so repeated searches from one
            # position do not always pick the same move.
            draw = np.random.default_rng(rng.randrange(2 ** 32)).dirichlet([alpha] * len(root.children))
            for child, share in zip(root.children.values(), draw):
                child.prior = (1 - fraction) * child.prior + fraction * float(share)
        limit = self.max_sims if max_sims is None else min(self.max_sims, max_sims)
        deadline = None if budget_s is None else time.perf_counter() + budget_s
        sims = 0
        while True:
            self.simulate(root, rng)
            sims += 1
            if sims >= limit:
                break
            if deadline is not None and time.perf_counter() >= deadline:
                break
        self.root = root
        self.last_stats = {"sims": sims, "evals": self.evals}
        return root

    def choose(self, state, budget_s, rng):
        """Return the move with the most visits after a time-limited search from a state."""
        root = self.search(state, rng, budget_s=budget_s)
        best = max(root.children.values(), key=lambda child: (child.visits, -child.move))
        return best.move


def sample_positions(count, seed=BASE_SEED):
    """Return up to count positions taken from random games played from the opening."""
    rng = random.Random(seed)
    positions = []
    while len(positions) < count:
        state = GAME.initial
        while True:
            moves = GAME.actions(state)
            if not moves:
                break
            positions.append(state)
            state = GAME.result(state, rng.choice(moves))
    return positions[:count]


def time_simulations(net, budget_s=BUDGET_S, positions=40, seed=BASE_SEED, c_puct=C_PUCT, opening_positions=10):
    """Time PUCT search over sampled positions and return speed and simulation statistics."""
    agent = PuctAgent(net, c_puct=c_puct)
    rng = random.Random(seed)
    states = sample_positions(positions, seed)
    agent.choose(states[0], budget_s, rng)
    total_sims = 0
    total_evals = 0
    total_time = 0.0
    per_move = []
    for state in states:
        started = time.perf_counter()
        agent.choose(state, budget_s, rng)
        total_time += time.perf_counter() - started
        per_move.append(agent.last_stats["sims"])
        total_sims += per_move[-1]
        total_evals += agent.last_stats["evals"]
    opening = per_move[:opening_positions]
    return {"sims_per_second": total_sims / total_time, "evals_per_second": total_evals / total_time,
            "mean_sims_per_move": total_sims / len(states), "min_sims_per_move": min(per_move),
            "opening_sims_per_move": sum(opening) / len(opening), "moves": len(states),
            "mean_move_time": total_time / len(states)}


def measure_timing(path=TIMING_CSV, budget_s=BUDGET_S, positions=40, seed=BASE_SEED, channels=CHANNELS,
                   blocks=BLOCKS):
    """Time the network on each device setup, write the rows to a CSV, and return them."""
    default_threads = torch.get_num_threads()
    setups = [("cpu", default_threads), ("cpu", 1)]
    if torch.cuda.is_available():
        setups.append(("cuda", default_threads))
    rows = []
    try:
        for device, threads in setups:
            torch.set_num_threads(threads)
            torch.manual_seed(seed)
            net = OthelloNet(channels, blocks).to(device).eval()
            result = time_simulations(net, budget_s, positions, seed)
            name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
            rows.append({"device": device, "device_name": name, "torch_threads": threads, "channels": channels,
                         "blocks": blocks, "batch_size": 1, "budget_s": budget_s, "moves": result["moves"],
                         "sims_per_second": round(result["sims_per_second"], 1),
                         "evals_per_second": round(result["evals_per_second"], 1),
                         "mean_sims_per_move": round(result["mean_sims_per_move"], 1),
                         "opening_sims_per_move": round(result["opening_sims_per_move"], 1),
                         "min_sims_per_move": result["min_sims_per_move"],
                         "mean_move_time": round(result["mean_move_time"], 4),
                         "torch_version": torch.__version__})
    finally:
        torch.set_num_threads(default_threads)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows

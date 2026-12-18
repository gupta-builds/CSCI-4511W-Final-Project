import math
import multiprocessing
import os
import random

import torch

from config import BASE_SEED, C_PUCT, DIRICHLET_ALPHA, DIRICHLET_FRACTION, SIMS, TEMPERATURE_PLIES
from learning.network import OthelloNet, configure_threads, encode
from learning.puct import PuctAgent
from othello.board import SQUARES, Othello

GAME = Othello()


def visit_policy(root):
    target = torch.zeros(SQUARES)
    total = sum(child.visits for child in root.children.values())
    for move, child in root.children.items():
        target[move] = child.visits / total
    return target


def pick_move(root, placements, rng):
    if placements < TEMPERATURE_PLIES:
        moves = list(root.children)
        weights = [root.children[m].visits for m in moves]
        return rng.choices(moves, weights=weights)[0]
    return max(root.children.values(), key=lambda child: (child.visits, -child.move)).move


def play_game(net, seed=BASE_SEED, sims=SIMS, c_puct=C_PUCT, noise=(DIRICHLET_ALPHA, DIRICHLET_FRACTION)):
    rng = random.Random(seed)
    agent = PuctAgent(net, c_puct=c_puct, max_sims=sims)
    state = GAME.initial
    planes, targets, players, moves = [], [], [], []
    placements = 0
    while GAME.actions(state):
        root = agent.search(state, rng, max_sims=sims, noise=noise)
        planes.append(encode(state))
        targets.append(visit_policy(root))
        players.append(state.to_move)
        move = pick_move(root, placements, rng)
        moves.append(move)
        state = GAME.result(state, move)
        placements += 1
    outcomes = torch.tensor([float(GAME.utility(state, p)) for p in players])
    return {"planes": torch.stack(planes), "pi": torch.stack(targets), "z": outcomes, "placements": placements,
            "moves": moves}


def generate_games(net, games, seed=BASE_SEED, sims=SIMS, c_puct=C_PUCT, noise=(DIRICHLET_ALPHA, DIRICHLET_FRACTION)):
    configure_threads()
    return [play_game(net, seed + index, sims, c_puct, noise) for index in range(games)]


def play_chunk(job):
    weights, channels, blocks, seeds, sims, c_puct, noise = job
    configure_threads()
    net = OthelloNet(channels, blocks)
    net.load_state_dict(weights)
    net.eval()
    return [play_game(net, seed, sims, c_puct, noise) for seed in seeds]


class SelfPlayPool:
    # Inference at batch size 1 is fastest on one CPU thread, so extra processes add throughput where a GPU would not.
    def __init__(self, workers):
        self.workers = workers
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(name, "1")
        self.pool = multiprocessing.get_context("spawn").Pool(workers)

    def generate(self, net, games, seed=BASE_SEED, sims=SIMS, c_puct=C_PUCT,
                 noise=(DIRICHLET_ALPHA, DIRICHLET_FRACTION)):
        weights = {key: value.detach().cpu() for key, value in net.state_dict().items()}
        channels, blocks = net.stem[0].out_channels, len(net.trunk)
        size = max(1, math.ceil(games / (4 * self.workers)))
        seeds = [seed + index for index in range(games)]
        jobs = [(weights, channels, blocks, seeds[start:start + size], sims, c_puct, noise)
                for start in range(0, games, size)]
        return [game for part in self.pool.map(play_chunk, jobs, chunksize=1) for game in part]

    def close(self):
        self.pool.close()
        self.pool.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.terminate()
        self.pool.join()
        return False

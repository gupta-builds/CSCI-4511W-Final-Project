import random

import torch

from config import BASE_SEED, C_PUCT, DIRICHLET_ALPHA, DIRICHLET_FRACTION, SIMS, TEMPERATURE_PLIES
from learning.network import configure_threads, encode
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

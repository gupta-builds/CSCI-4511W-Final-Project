import random

import torch

from config import BASE_SEED, TEMPERATURE_PLIES
from learning.network import OthelloNet, encode
from learning.puct import PuctAgent, PuctNode
from learning.selfplay import generate_games, pick_move, play_game
from othello.board import BLACK, Othello

GAME = Othello()


def untrained_net():
    torch.manual_seed(BASE_SEED)
    return OthelloNet().eval()


def test_a_game_has_consistent_targets():
    game = play_game(untrained_net(), seed=BASE_SEED, sims=8)
    count = game["planes"].shape[0]
    assert game["planes"].shape == (count, 4, 6, 6)
    assert game["pi"].shape == (count, 36)
    assert game["z"].shape == (count,)
    assert count == len(game["moves"]) == game["placements"]
    legal = game["planes"][:, 2].reshape(count, 36)
    assert torch.allclose(game["pi"].sum(dim=1), torch.ones(count), atol=1e-6)
    assert float((game["pi"] * (1 - legal)).sum()) == 0.0
    assert set(game["z"].tolist()) <= {-1.0, 0.0, 1.0}


def test_replaying_the_moves_reproduces_planes_and_z():
    game = play_game(untrained_net(), seed=BASE_SEED + 3, sims=8)
    state = GAME.initial
    players = []
    for index, move in enumerate(game["moves"]):
        assert torch.equal(encode(state), game["planes"][index])
        players.append(state.to_move)
        assert game["pi"][index][move] > 0
        state = GAME.result(state, move)
    assert GAME.terminal_test(state)
    expected = [float(GAME.utility(state, p)) for p in players]
    assert game["z"].tolist() == expected


def test_same_seed_gives_the_same_game():
    net = untrained_net()
    first = play_game(net, seed=7, sims=6)
    second = play_game(net, seed=7, sims=6)
    assert first["moves"] == second["moves"]
    assert torch.equal(first["pi"], second["pi"])


def test_generate_games_returns_one_entry_per_game():
    games = generate_games(untrained_net(), 2, seed=BASE_SEED, sims=4)
    assert len(games) == 2
    assert games[0]["moves"] != [] and games[1]["moves"] != []


def test_root_noise_keeps_priors_normalised_and_changes_them():
    net = untrained_net()
    plain = PuctAgent(net, max_sims=2).search(GAME.initial, random.Random(1), max_sims=2)
    noisy = PuctAgent(net, max_sims=2).search(GAME.initial, random.Random(1), max_sims=2, noise=(1.0, 0.25))
    plain_priors = [c.prior for c in plain.children.values()]
    noisy_priors = [c.prior for c in noisy.children.values()]
    assert abs(sum(noisy_priors) - 1.0) < 1e-6
    assert plain_priors != noisy_priors


def make_root(visits):
    root = PuctNode(GAME.initial)
    for move, count in visits.items():
        child = PuctNode(GAME.result(GAME.initial, move), parent=root, move=move, mover=BLACK)
        child.visits = count
        root.children[move] = child
    return root


def test_temperature_rule():
    root = make_root({8: 5, 13: 30, 22: 0, 27: 30})
    assert pick_move(root, TEMPERATURE_PLIES, random.Random(1)) == 13
    picks = {pick_move(root, 0, random.Random(seed)) for seed in range(200)}
    assert picks <= {8, 13, 27}
    assert len(picks) > 1

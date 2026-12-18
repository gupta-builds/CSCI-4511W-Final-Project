import csv
import random

import pytest
import torch

from config import BASE_SEED
from learning.network import OthelloNet
from learning.puct import PuctAgent, measure_timing, sample_positions, time_simulations
from othello.board import BLACK, Othello, State
from tests.test_board import make_board
from tests.test_network import random_states

GAME = Othello()


class CountingNet(OthelloNet):
    calls = 0

    def forward(self, planes):
        self.calls += 1
        return super().forward(planes)


def make_net(counting=False):
    torch.manual_seed(BASE_SEED)
    return (CountingNet() if counting else OthelloNet()).eval()


@pytest.mark.parametrize("max_sims", [1, 50])
def test_returns_a_legal_square_on_random_positions(max_sims):
    agent = PuctAgent(make_net(), c_puct=3.0, max_sims=max_sims)
    rng = random.Random(BASE_SEED)
    for state in random_states(20):
        assert agent.choose(state, 60.0, rng) in GAME.actions(state)
        assert agent.last_stats["sims"] == max_sims


def test_root_visit_counts_sum_to_the_simulations():
    agent = PuctAgent(make_net(), max_sims=40)
    root = agent.search(GAME.initial, random.Random(BASE_SEED), max_sims=40)
    assert sum(child.visits for child in root.children.values()) == 40
    assert root.visits == 40
    assert agent.last_stats["sims"] == 40


def test_uniform_priors_are_equal():
    agent = PuctAgent(make_net(), priors="uniform", max_sims=5)
    for state in random_states(10):
        root = agent.search(state, random.Random(BASE_SEED), max_sims=5)
        priors = {child.prior for child in root.children.values()}
        assert len(priors) == 1
        assert abs(sum(child.prior for child in root.children.values()) - 1.0) < 1e-9


def test_network_priors_sum_to_one_and_differ():
    agent = PuctAgent(make_net(), max_sims=5)
    root = agent.search(GAME.initial, random.Random(BASE_SEED), max_sims=5)
    priors = [child.prior for child in root.children.values()]
    assert abs(sum(priors) - 1.0) < 1e-5
    assert len(set(round(p, 8) for p in priors)) > 1


def test_random_playout_with_uniform_priors_never_calls_the_network():
    net = make_net(counting=True)
    agent = PuctAgent(net, priors="uniform", leaf_value="random_playout", max_sims=30)
    agent.choose(GAME.initial, 60.0, random.Random(BASE_SEED))
    assert net.calls == 0


def test_random_playout_with_network_priors_uses_the_network_only_for_priors():
    net = make_net(counting=True)
    agent = PuctAgent(net, leaf_value="random_playout", max_sims=30)
    agent.choose(GAME.initial, 60.0, random.Random(BASE_SEED))
    assert 0 < net.calls <= 31


def test_value_fn_replaces_the_network_value():
    net = make_net(counting=True)
    agent = PuctAgent(net, priors="uniform", value_fn=lambda s: 0.25, max_sims=20)
    agent.choose(GAME.initial, 60.0, random.Random(BASE_SEED))
    assert net.calls == 0


def test_backup_sign_follows_the_player_who_moved():
    agent = PuctAgent(None, priors="uniform", value_fn=lambda s: 0.3, max_sims=1)
    root = agent.search(GAME.initial, random.Random(BASE_SEED), max_sims=1)
    visited = [c for c in root.children.values() if c.visits]
    assert len(visited) == 1
    assert visited[0].mover == BLACK
    assert visited[0].state.to_move == -BLACK
    assert visited[0].wins == pytest.approx(-0.3)


def test_backup_sign_is_not_flipped_on_a_forfeit():
    board = make_board(["XO....",
                        "......",
                        "......",
                        "......",
                        "......",
                        "XO...."])
    agent = PuctAgent(None, priors="uniform", value_fn=lambda s: 0.3, max_sims=1)
    root = agent.search(State(board, BLACK), random.Random(BASE_SEED), max_sims=1)
    visited = [c for c in root.children.values() if c.visits][0]
    assert visited.state.to_move == BLACK
    assert visited.wins == pytest.approx(0.3)


def test_terminal_leaf_uses_the_utility_for_either_color():
    black_board = make_board(["XO....", "......", "......", "......", "......", "......"])
    white_board = make_board(["OX....", "......", "......", "......", "......", "......"])
    for board, player in ((black_board, BLACK), (white_board, -BLACK)):
        agent = PuctAgent(None, priors="uniform", value_fn=lambda s: 0.0, max_sims=1)
        root = agent.search(State(board, player), random.Random(BASE_SEED), max_sims=1)
        child = root.children[2]
        assert child.visits == 1
        assert GAME.terminal_test(child.state)
        assert child.wins == 1.0


def test_budget_stops_the_search():
    agent = PuctAgent(make_net(), max_sims=100000)
    agent.choose(GAME.initial, 0.05, random.Random(BASE_SEED))
    assert 1 <= agent.last_stats["sims"] < 100000


def test_timing_measurement_writes_a_csv(tmp_path):
    path = tmp_path / "timing.csv"
    rows = measure_timing(path=path, positions=3)
    written = list(csv.DictReader(open(path)))
    assert len(written) == len(rows) >= 1
    assert written[0]["device"] == "cpu"
    assert {"evals_per_second", "opening_sims_per_move", "torch_threads"} <= set(written[0])
    assert float(written[0]["sims_per_second"]) > 0
    assert len(sample_positions(5)) == 5
    result = time_simulations(make_net(), budget_s=0.02, positions=3)
    assert result["mean_sims_per_move"] >= 1

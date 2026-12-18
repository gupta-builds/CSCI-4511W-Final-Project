import random

import torch

from config import BASE_SEED
from learning.network import OthelloNet, encode, masked_policy
from othello.board import BLACK, WHITE, Othello, State, legal_moves
from tests.test_board import random_game

GAME = Othello()


def random_states(count, seed=BASE_SEED):
    rng = random.Random(seed)
    states = []
    while len(states) < count:
        positions, _ = random_game(rng)
        states.extend(State(b, p) for b, p in positions)
    return states[:count]


def test_output_shapes_for_a_batch_of_eight():
    torch.manual_seed(BASE_SEED)
    net = OthelloNet().eval()
    batch = torch.stack([encode(s) for s in random_states(8)])
    with torch.no_grad():
        logits, value = net(batch)
    assert batch.shape == (8, 4, 6, 6)
    assert logits.shape == (8, 36)
    assert value.shape == (8,)


def test_masked_policy_is_zero_on_illegal_squares_and_sums_to_one():
    torch.manual_seed(BASE_SEED)
    net = OthelloNet().eval()
    for state in random_states(30):
        legal = legal_moves(state.board, state.to_move)
        with torch.no_grad():
            logits, _ = net(encode(state).unsqueeze(0))
        policy = masked_policy(logits[0], legal)
        assert policy.shape == (36,)
        assert abs(float(policy.sum()) - 1.0) < 1e-6
        illegal = [s for s in range(36) if s not in legal]
        assert float(policy[illegal].abs().sum()) == 0.0
        assert all(float(policy[s]) > 0 for s in legal)


def test_value_is_strictly_inside_the_interval():
    torch.manual_seed(BASE_SEED)
    net = OthelloNet().eval()
    batch = torch.stack([encode(s) for s in random_states(200)])
    with torch.no_grad():
        _, value = net(batch)
    assert float(value.max()) < 1.0
    assert float(value.min()) > -1.0


def test_encode_planes():
    for state in random_states(100):
        planes = encode(state)
        assert planes.shape == (4, 6, 6)
        assert float((planes[0] * planes[1]).sum()) == 0.0
        legal = legal_moves(state.board, state.to_move)
        assert [i for i in range(36) if planes[2].flatten()[i] == 1.0] == legal
        expected = 1.0 if state.to_move == BLACK else 0.0
        assert bool((planes[3] == expected).all())


def test_encode_is_from_the_side_to_move():
    black = encode(GAME.initial)
    white_state = State(GAME.initial.board, WHITE)
    white = encode(white_state)
    assert torch.equal(black[0], white[1])
    assert torch.equal(black[1], white[0])


def test_start_position_hand_check():
    planes = encode(GAME.initial)
    assert [i for i in range(36) if planes[0].flatten()[i] == 1.0] == [15, 20]
    assert [i for i in range(36) if planes[1].flatten()[i] == 1.0] == [14, 21]
    assert [i for i in range(36) if planes[2].flatten()[i] == 1.0] == [8, 13, 22, 27]
    assert bool((planes[3] == 1.0).all())
    torch.manual_seed(BASE_SEED)
    net = OthelloNet().eval()
    with torch.no_grad():
        logits, _ = net(planes.unsqueeze(0))
    policy = masked_policy(logits[0], [8, 13, 22, 27])
    assert float(policy[[8, 13, 22, 27]].sum()) > 0.999999
    assert float(policy[14]) == 0.0

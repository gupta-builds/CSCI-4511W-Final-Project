import numpy as np
import torch
from torch import nn

from config import TORCH_THREADS
from othello.board import BLACK, SIZE, SQUARES, legal_moves


def configure_threads():
    """Set the torch thread count to TORCH_THREADS for this process."""
    torch.set_num_threads(TORCH_THREADS)


def encode(state):
    """Encode a state as a 4-plane float tensor of own, opponent, legal and side planes."""
    board = np.array(state.board, dtype=np.int8)
    player = state.to_move
    planes = np.zeros((4, SIZE, SIZE), dtype=np.float32)
    planes[0] = (board == player).reshape(SIZE, SIZE)
    planes[1] = (board == -player).reshape(SIZE, SIZE)
    for square in legal_moves(state.board, player):
        planes[2].flat[square] = 1.0
    if player == BLACK:
        planes[3] = 1.0
    return torch.from_numpy(planes)


# The skip connection lets the trunk stay trainable with depth by adding each block input back.
class ResidualBlock(nn.Module):
    """Two 3x3 conv layers with batch norm and a skip connection."""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        """Run two conv and batch norm layers, add the input back, and apply ReLU."""
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + x)


# One shared trunk feeds a policy head and a value head, so both learn from the same board features.
class OthelloNet(nn.Module):
    """Policy and value network: returns move logits per square and a tanh value per position."""
    def __init__(self, channels=32, blocks=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(4, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.ReLU())
        self.trunk = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.policy_head = nn.Sequential(nn.Conv2d(channels, 2, 1), nn.BatchNorm2d(2), nn.ReLU(), nn.Flatten(),
                                         nn.Linear(2 * SQUARES, SQUARES))
        self.value_head = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.BatchNorm2d(1), nn.ReLU(), nn.Flatten(),
                                        nn.Linear(SQUARES, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, planes):
        """Return the policy logits and the squeezed scalar value for a batch of planes."""
        features = self.trunk(self.stem(planes))
        return self.policy_head(features), self.value_head(features).squeeze(-1)


def masked_policy(logits, legal_squares):
    """Softmax the logits over legal squares only, so illegal squares get zero probability."""
    masked = torch.full_like(logits, float("-inf"))
    index = torch.as_tensor(legal_squares, dtype=torch.long, device=logits.device)
    masked[index] = logits[index]
    return torch.softmax(masked, dim=0)

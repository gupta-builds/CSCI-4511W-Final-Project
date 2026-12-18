from dataclasses import dataclass

from aima.games import Game

BLACK   = 1
WHITE   = -1
EMPTY   = 0
SIZE    = 6
SQUARES = 36

DIRECTIONS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _build_rays():
    """Return, for each square, its rays of two or more squares in each direction."""
    rays = []
    for square in range(SQUARES):
        row, col = divmod(square, SIZE)
        square_rays = []
        for d_row, d_col in DIRECTIONS:
            ray = []
            r, c = row + d_row, col + d_col
            while 0 <= r < SIZE and 0 <= c < SIZE:
                ray.append(r * SIZE + c)
                r += d_row
                c += d_col
            if len(ray) >= 2:
                square_rays.append(tuple(ray))
        rays.append(tuple(square_rays))
    return tuple(rays)


RAYS = _build_rays()


def _start_board():
    """Return the standard start board with the four centre discs."""
    board = [EMPTY] * SQUARES
    board[14] = WHITE
    board[21] = WHITE
    board[15] = BLACK
    board[20] = BLACK
    return tuple(board)


START_BOARD = _start_board()


class IllegalMove(Exception):
    """Raised when a move flips no discs, so it is not legal for that player."""


@dataclass(frozen=True, slots=True)
class State:
    """Immutable position: the 36-square board tuple and the side to move."""
    board: tuple
    to_move: int


def flips(board, player, square):
    """Return the squares a move at square would flip for player, or an empty list."""
    if board[square] != EMPTY:
        return []
    opponent = -player
    flipped = []
    for ray in RAYS[square]:
        if board[ray[0]] != opponent:
            continue
        run = []
        for target in ray:
            value = board[target]
            if value == opponent:
                run.append(target)
            else:
                if value == player:
                    flipped.extend(run)
                break
    return flipped


def _can_move(board, player, square):
    """Return True if player has a flipping move at the square."""
    if board[square] != EMPTY:
        return False
    opponent = -player
    for ray in RAYS[square]:
        if board[ray[0]] != opponent:
            continue
        for target in ray[1:]:
            value = board[target]
            if value == player:
                return True
            if value != opponent:
                break
    return False


def has_move(board, player):
    """Return True if player has at least one legal move on the board."""
    for square in range(SQUARES):
        if _can_move(board, player, square):
            return True
    return False


def legal_moves(board, player):
    """Return the sorted list of squares where player can legally move."""
    return [square for square in range(SQUARES) if _can_move(board, player, square)]


def apply_move(board, player, square):
    """Return a new board after player plays square, raising IllegalMove if no discs flip."""
    flipped = flips(board, player, square)
    if not flipped:
        raise IllegalMove(square)
    new_board = list(board)
    new_board[square] = player
    for target in flipped:
        new_board[target] = player
    return tuple(new_board)


def disc_counts(board):
    """Return the (black, white) disc counts for a board."""
    return board.count(BLACK), board.count(WHITE)


class Othello(Game):
    """6x6 Othello game: start position and the rules as methods."""
    def __init__(self):
        self.initial = State(START_BOARD, BLACK)

    def actions(self, state):
        """Return the legal moves for the side to move in state."""
        return legal_moves(state.board, state.to_move)

    def result(self, state, move):
        """Return the state after the move, passing the turn when the opponent has no move."""
        board = apply_move(state.board, state.to_move, move)
        opponent = -state.to_move
        if has_move(board, opponent):
            next_player = opponent
        elif has_move(board, state.to_move):
            next_player = state.to_move
        else:
            next_player = opponent
        return State(board, next_player)

    def utility(self, state, player):
        """Return +1, -1 or 0 for player by disc margin: win, loss or draw."""
        black, white = disc_counts(state.board)
        margin = black - white
        outcome = (margin > 0) - (margin < 0)
        return outcome * player

    def terminal_test(self, state):
        """Return True when neither side has a legal move."""
        return not has_move(state.board, state.to_move) and not has_move(state.board, -state.to_move)

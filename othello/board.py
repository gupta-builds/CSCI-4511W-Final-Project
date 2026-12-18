from dataclasses import dataclass

from aima.games import Game

BLACK   = 1
WHITE   = -1
EMPTY   = 0
SIZE    = 6
SQUARES = 36

DIRECTIONS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _build_rays():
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
    board = [EMPTY] * SQUARES
    board[14] = WHITE
    board[21] = WHITE
    board[15] = BLACK
    board[20] = BLACK
    return tuple(board)


START_BOARD = _start_board()


class IllegalMove(Exception):
    pass


@dataclass(frozen=True, slots=True)
class State:
    board: tuple
    to_move: int


def flips(board, player, square):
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
    for square in range(SQUARES):
        if _can_move(board, player, square):
            return True
    return False


def legal_moves(board, player):
    return [square for square in range(SQUARES) if _can_move(board, player, square)]


def apply_move(board, player, square):
    flipped = flips(board, player, square)
    if not flipped:
        raise IllegalMove(square)
    new_board = list(board)
    new_board[square] = player
    for target in flipped:
        new_board[target] = player
    return tuple(new_board)


def disc_counts(board):
    return board.count(BLACK), board.count(WHITE)


class Othello(Game):
    def __init__(self):
        self.initial = State(START_BOARD, BLACK)

    def actions(self, state):
        return legal_moves(state.board, state.to_move)

    def result(self, state, move):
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
        black, white = disc_counts(state.board)
        margin = black - white
        outcome = (margin > 0) - (margin < 0)
        return outcome * player

    def terminal_test(self, state):
        return not has_move(state.board, state.to_move) and not has_move(state.board, -state.to_move)

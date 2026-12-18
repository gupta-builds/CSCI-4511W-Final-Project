from config import E2_CLASS_WEIGHTS, E3_CORNER_WEIGHT, E3_MOBILITY_WEIGHT
from othello.board import BLACK, SIZE, SQUARES, WHITE, has_move, legal_moves

CORNERS = (0, 5, 30, 35)


def square_class(square):
    """Return the region name of a square: corner, c_square, x_square, edge, or interior."""
    row, col = divmod(square, SIZE)
    last = SIZE - 1
    on_row_edge = row in (0, last)
    on_col_edge = col in (0, last)
    if on_row_edge and on_col_edge:
        return "corner"
    near_row = row in (1, last - 1)
    near_col = col in (1, last - 1)
    if on_row_edge and near_col or on_col_edge and near_row:
        return "c_square"
    if near_row and near_col:
        return "x_square"
    if on_row_edge or on_col_edge:
        return "edge"
    return "interior"


SQUARE_WEIGHTS = tuple(E2_CLASS_WEIGHTS[square_class(s)] for s in range(SQUARES))
WEIGHT_TOTAL = sum(abs(w) for w in SQUARE_WEIGHTS)


def final_value(board, player):
    """Return +1, 0 or -1 for player from the final disc margin."""
    margin = board.count(BLACK) - board.count(WHITE)
    return ((margin > 0) - (margin < 0)) * player


def is_final(board):
    """Return True when neither side has a legal move."""
    return not has_move(board, BLACK) and not has_move(board, WHITE)


def disc_difference(state, player):
    """Return the disc margin for player scaled by board size, or the result if game over."""
    board = state.board
    if is_final(board):
        return float(final_value(board, player))
    return player * (board.count(BLACK) - board.count(WHITE)) / SQUARES


def square_weights(state, player):
    """Return the positional square-weight score for player, or the result if game over."""
    board = state.board
    if is_final(board):
        return float(final_value(board, player))
    total = 0
    for weight, value in zip(SQUARE_WEIGHTS, board):
        total += weight * value
    return player * total / WEIGHT_TOTAL


def mobility_corners(state, player):
    """Return a mobility and corner score for player, or the result if the game is over."""
    board = state.board
    mine = len(legal_moves(board, player))
    theirs = len(legal_moves(board, -player))
    if mine == 0 and theirs == 0:
        return float(final_value(board, player))
    corner_gap = sum(board[c] for c in CORNERS) * player
    return (E3_MOBILITY_WEIGHT * (mine - theirs) / max(1, mine + theirs)
            + E3_CORNER_WEIGHT * corner_gap / len(CORNERS))


EVALUATIONS = {"E1": disc_difference, "E2": square_weights, "E3": mobility_corners}

N = 6

STEPS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


def to_grid(flat):
    return [list(flat[r * N:(r + 1) * N]) for r in range(N)]


def to_flat(grid):
    return tuple(cell for row in grid for cell in row)


def flipped_set(grid, player, row, col):
    if grid[row][col] != 0:
        return set()
    result = set()
    for dr, dc in STEPS:
        line = []
        r = row + dr
        c = col + dc
        while 0 <= r < N and 0 <= c < N and grid[r][c] == -player:
            line.append((r, c))
            r += dr
            c += dc
        closed = 0 <= r < N and 0 <= c < N and grid[r][c] == player
        if closed and line:
            result.update(line)
    return result


def legal_set(grid, player):
    found = set()
    for row in range(N):
        for col in range(N):
            if flipped_set(grid, player, row, col):
                found.add((row, col))
    return found


def play(grid, player, row, col):
    taken = flipped_set(grid, player, row, col)
    if not taken:
        raise ValueError((row, col))
    out = [line[:] for line in grid]
    out[row][col] = player
    for r, c in taken:
        out[r][c] = player
    return out


def legal_squares(flat, player):
    """Return the sorted square indices where the player can legally move."""
    return sorted(r * N + c for r, c in legal_set(to_grid(flat), player))


def result_board(flat, player, square):
    """Return the flat board after the player plays the given square."""
    row, col = divmod(square, N)
    return to_flat(play(to_grid(flat), player, row, col))

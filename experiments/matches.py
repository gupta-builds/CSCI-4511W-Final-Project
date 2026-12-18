import csv
import gc
import logging
import random
import time

from config import BASE_SEED, GAMES_CSV, N_OPENINGS, OPENING_PLACEMENTS, OPENINGS_CSV, OVERRUN_TOLERANCE
from learning.network import configure_threads
from othello.board import BLACK, WHITE, Othello, disc_counts

LOG = logging.getLogger(__name__)
GAME = Othello()

GAME_COLUMNS = ["pairing", "opening_id", "black", "white", "winner", "black_discs", "white_discs",
                "placements", "forfeits", "mean_move_time", "max_move_time", "mean_sims",
                "device", "seed", "mean_depth", "overruns", "black_mean_time", "white_mean_time"]


def make_openings(n=N_OPENINGS, seed=BASE_SEED, placements=OPENING_PLACEMENTS):
    """Return n distinct random opening sequences of legal placements as tuples."""
    rng = random.Random(seed)
    # Random legal placements give each pairing varied starting positions, so results are not tied to
    # one fixed line.
    openings = []
    seen = set()
    while len(openings) < n:
        state = GAME.initial
        squares = []
        for _ in range(placements):
            moves = GAME.actions(state)
            if not moves:
                break
            square = rng.choice(moves)
            squares.append(square)
            state = GAME.result(state, square)
        if len(squares) < placements or not GAME.actions(state):
            continue
        key = tuple(squares)
        if key in seen:
            continue
        seen.add(key)
        openings.append(key)
    return openings


def save_openings(openings, path=OPENINGS_CSV):
    """Write the openings to a CSV file with one row per opening."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["opening_id"] + [f"square_{i + 1}" for i in range(len(openings[0]))])
        for index, opening in enumerate(openings):
            writer.writerow([index] + list(opening))


def timed_choose(agent, state, budget_s, rng):
    """Time one agent move with garbage collection paused; return the square and seconds."""
    # Garbage collection is paused during the timed call so a collector pause cannot count against the
    # agent's clock.
    gc.collect()
    gc.disable()
    try:
        started = time.perf_counter()
        square = agent.choose(state, budget_s, rng)
        elapsed = time.perf_counter() - started
    finally:
        gc.enable()
    return square, elapsed


def play_match(agent_a, agent_b, opening, a_color, budget_s, seed):
    """Play one timed game from an opening and return its result, move log and overruns."""
    rng = random.Random(seed)
    state = GAME.initial
    forfeits = 0
    placements = 0
    for square in opening:
        mover = state.to_move
        state = GAME.result(state, square)
        placements += 1
        if state.to_move == mover:
            forfeits += 1
    agents = {a_color: agent_a, -a_color: agent_b}
    moves_log = []
    overruns = 0
    while True:
        legal = GAME.actions(state)
        if not legal:
            break
        mover = state.to_move
        agent = agents[mover]
        square, elapsed = timed_choose(agent, state, budget_s, rng)
        if square not in legal:
            raise AssertionError(f"{agent.name} returned illegal square {square}")
        stats = getattr(agent, "last_stats", {}) or {}
        moves_log.append({"ply": placements + 1, "agent": agent.name, "color": mover, "time": elapsed,
                          "sims": stats.get("sims"), "depth": stats.get("depth")})
        if elapsed > budget_s * (1 + OVERRUN_TOLERANCE):
            overruns += 1
            LOG.warning("overrun: %s took %.4f s against a budget of %.4f s (ply %d, seed %d)",
                        agent.name, elapsed, budget_s, placements + 1, seed)
        state = GAME.result(state, square)
        placements += 1
        if state.to_move == mover:
            forfeits += 1
    black, white = disc_counts(state.board)
    if black > white:
        winner = agents[BLACK].name
    elif white > black:
        winner = agents[WHITE].name
    else:
        winner = "draw"
    return {"black": agents[BLACK].name, "white": agents[WHITE].name, "winner": winner,
            "black_discs": black, "white_discs": white, "placements": placements, "forfeits": forfeits,
            "moves": moves_log, "overruns": overruns, "seed": seed,
            "device": getattr(agent_a, "device", None) or getattr(agent_b, "device", None) or "cpu"}


def _mean(values):
    """Return the mean of the values that are not None, or an empty string when none remain."""
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else ""


def game_row(result, pairing, opening_id):
    """Turn one match result into a row of the games CSV."""
    moves = result["moves"]
    times = [m["time"] for m in moves]
    return {"pairing": pairing, "opening_id": opening_id, "black": result["black"], "white": result["white"],
            "winner": result["winner"], "black_discs": result["black_discs"],
            "white_discs": result["white_discs"], "placements": result["placements"],
            "forfeits": result["forfeits"], "mean_move_time": _mean(times),
            "max_move_time": max(times) if times else "",
            "mean_sims": _mean([m["sims"] for m in moves]), "device": result["device"],
            "seed": result["seed"], "mean_depth": _mean([m["depth"] for m in moves]),
            "overruns": result["overruns"],
            "black_mean_time": _mean([m["time"] for m in moves if m["color"] == BLACK]),
            "white_mean_time": _mean([m["time"] for m in moves if m["color"] == WHITE])}


def append_row(path, row):
    """Append one game row to a CSV file, writing the header if the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=GAME_COLUMNS)
        if fresh:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def game_seed(opening_id, pair_index, color_index, base_seed=BASE_SEED):
    """Return the seed of one game from its opening, pairing and color index."""
    return base_seed + 10000 * opening_id + 10 * pair_index + color_index


def run_block(agents, pairings, openings, budget_s, path=GAMES_CSV, base_seed=BASE_SEED, on_game=None, skip=None,
              stop=None):
    """Play each pairing on each opening in both colours and append every game to the CSV."""
    configure_threads()
    for opening_id, opening in enumerate(openings):
        if stop is not None and stop():
            return
        for pair_index, (name_a, name_b) in enumerate(pairings):
            for color_index, a_color in enumerate((BLACK, WHITE)):
                pairing = f"{name_a}_vs_{name_b}"
                if skip is not None and (pairing, opening_id, name_a if a_color == BLACK else name_b) in skip:
                    continue
                seed = game_seed(opening_id, pair_index, color_index, base_seed)
                result = play_match(agents[name_a], agents[name_b], opening, a_color, budget_s, seed)
                row = game_row(result, pairing, opening_id)
                append_row(path, row)
                if on_game is not None:
                    on_game(row, result)

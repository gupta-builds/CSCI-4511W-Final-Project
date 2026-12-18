import csv
import math
import statistics

import numpy as np

from config import AGENT_LABELS, BASE_SEED

AGENTS = list(AGENT_LABELS)
HAND_CRAFTED = ("ab_disc", "ab_square", "ab_mobility")
ANCHOR = "random"
RESAMPLES = 1000
Z_95 = 1.96
PSEUDO_GAMES = 0.01
ELO_COLUMNS = ["agent", "elo", "ci_low", "ci_high"]


def read_games(path):
    """Read a games CSV file and return its rows as a list of dictionaries."""
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def game_score(row, agent):
    """Return 1, 0.5 or 0 for the agent in one game row."""
    if row["winner"] == "draw":
        return 0.5
    return 1.0 if row["winner"] == agent else 0.0


def pair_scores(rows, agent_a, agent_b):
    """Return agent_a's mean score for each opening that was played in both colours."""
    by_opening = {}
    for row in rows:
        if {row["black"], row["white"]} == {agent_a, agent_b}:
            by_opening.setdefault(int(row["opening_id"]), []).append(game_score(row, agent_a))
    return [sum(scores) / len(scores) for _, scores in sorted(by_opening.items()) if len(scores) == 2]


def interval(scores):
    """Return the mean and its 95 percent interval, or NaNs when there are no scores."""
    count = len(scores)
    if count == 0:
        return math.nan, math.nan, math.nan
    mean = sum(scores) / count
    if count < 2:
        return mean, mean, mean
    # Each score is one opening, so the width comes from the spread across openings, not from single games.
    half = Z_95 * statistics.stdev(scores) / math.sqrt(count)
    return mean, mean - half, mean + half


def pairing_score(rows, agent_a, agent_b):
    """Return agent_a's score, interval bounds and opening count against agent_b."""
    scores = pair_scores(rows, agent_a, agent_b)
    mean, low, high = interval(scores)
    return {"score": mean, "low": low, "high": high, "openings": len(scores)}


def tally(rows, agents):
    """Return the win and game count matrices between all agents, with a draw as half a win."""
    index = {name: i for i, name in enumerate(agents)}
    wins = np.zeros((len(agents), len(agents)))
    games = np.zeros((len(agents), len(agents)))
    for row in rows:
        if row["black"] in index and row["white"] in index:
            black, white = index[row["black"]], index[row["white"]]
            score = game_score(row, row["black"])
            wins[black, white] += score
            wins[white, black] += 1.0 - score
            games[black, white] += 1
            games[white, black] += 1
    return wins, games


# The ratings have no closed form, so they are fitted by iteration. A tiny pseudo-count of draws keeps an
# agent with a perfect record from getting an infinite rating.
def fit_strengths(wins, games, anchor, pseudo=PSEUDO_GAMES, iterations=20000, tolerance=1e-12, start=None):
    """Fit Bradley-Terry strengths by iteration and return their logs, anchored at one agent."""
    size = len(wins)
    off_diagonal = 1.0 - np.eye(size)
    wins = wins + 0.5 * pseudo * off_diagonal
    games = games + pseudo * off_diagonal
    totals = wins.sum(axis=1)
    strength = np.ones(size) if start is None else np.exp(start - start[anchor])
    for _ in range(iterations):
        denominator = (games / (strength[:, None] + strength[None, :])).sum(axis=1)
        updated = totals / denominator
        updated = updated / updated[anchor]
        gap = np.max(np.abs(np.log(updated) - np.log(strength)))
        strength = updated
        if gap < tolerance:
            break
    return np.log(strength)


def to_elo(theta):
    """Convert a log strength to the Elo scale."""
    return 400.0 * theta / math.log(10.0)


def elo_ratings(rows, agents=AGENTS, anchor=ANCHOR):
    """Return each agent's Elo rating from the games, with the anchor agent at zero."""
    wins, games = tally(rows, agents)
    theta = fit_strengths(wins, games, list(agents).index(anchor))
    return dict(zip(agents, to_elo(theta).tolist()))


# Whole openings are resampled, so both colours of an opening stay together and the interval
# reflects the spread between openings.
def bootstrap_elo(rows, agents=AGENTS, anchor=ANCHOR, resamples=RESAMPLES, seed=BASE_SEED):
    """Return a 95 percent bootstrap Elo interval per agent, resampling whole openings."""
    agents = list(agents)
    anchor_index = agents.index(anchor)
    opening_ids = sorted({int(row["opening_id"]) for row in rows})
    by_opening = {opening: [] for opening in opening_ids}
    for row in rows:
        by_opening[int(row["opening_id"])].append(row)
    tallies = [tally(by_opening[opening], agents) for opening in opening_ids]
    win_stack = np.stack([t[0] for t in tallies])
    game_stack = np.stack([t[1] for t in tallies])
    start = fit_strengths(win_stack.sum(axis=0), game_stack.sum(axis=0), anchor_index)
    rng = np.random.default_rng(seed)
    samples = np.zeros((resamples, len(agents)))
    for draw in range(resamples):
        picks = rng.integers(0, len(opening_ids), size=len(opening_ids))
        counts = np.bincount(picks, minlength=len(opening_ids))
        wins = np.tensordot(counts, win_stack, axes=1)
        games = np.tensordot(counts, game_stack, axes=1)
        samples[draw] = to_elo(fit_strengths(wins, games, anchor_index, start=start))
    low = np.percentile(samples, 2.5, axis=0)
    high = np.percentile(samples, 97.5, axis=0)
    return {name: (float(low[i]), float(high[i])) for i, name in enumerate(agents)}


def elo_table(rows, agents=AGENTS, anchor=ANCHOR, resamples=RESAMPLES, seed=BASE_SEED):
    """Return one row per agent with its Elo rating and bootstrap interval."""
    ratings = elo_ratings(rows, agents, anchor)
    bounds = bootstrap_elo(rows, agents, anchor, resamples, seed)
    return [{"agent": name, "elo": ratings[name], "ci_low": bounds[name][0], "ci_high": bounds[name][1]}
            for name in agents]


def write_elo(rows, path, agents=AGENTS, anchor=ANCHOR, resamples=RESAMPLES, seed=BASE_SEED):
    """Write the Elo table to a CSV file rounded to two decimals and return it."""
    table = elo_table(rows, agents, anchor, resamples, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ELO_COLUMNS)
        writer.writeheader()
        for entry in table:
            writer.writerow({"agent": entry["agent"], "elo": round(entry["elo"], 2),
                             "ci_low": round(entry["ci_low"], 2), "ci_high": round(entry["ci_high"], 2)})
    return table


def strongest_handcrafted(rows, candidates=HAND_CRAFTED, agents=AGENTS):
    """Return the hand-crafted candidate with the highest Elo; ties go to the name sorted last."""
    ratings = elo_ratings(rows, agents)
    return max(candidates, key=lambda name: (ratings[name], name))

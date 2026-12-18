import argparse
import csv
import itertools
import logging
import re
from pathlib import Path

import torch

from agents.baselines import AlphaBetaAgent, GreedyAgent, RandomAgent
from agents.evaluations import disc_difference, mobility_corners, square_weights
from agents.mcts import MctsAgent
from config import AGENT_LABELS, BASE_SEED, BUDGET_S, C_PUCT, N_OPENINGS, RESULTS_DIR, RUNS_DIR
from experiments.matches import GAME_COLUMNS, make_openings, run_block, save_openings
from experiments.stats import read_games, strongest_handcrafted
from learning.network import configure_threads, encode
from learning.puct import PuctAgent
from learning.train import load_net

LOG = logging.getLogger(__name__)

SMOKE_OPENINGS = 3
ABLATION_GAMES = 200
CROSS_GAMES = 200
ABLATION_SEED = BASE_SEED + 10_000_000
CROSS_SEED = BASE_SEED + 20_000_000
EXTRA_LABELS = {"value_only": "Value head only", "policy_only": "Policy head only",
                "cross_e3": "Learned search with E3 value", "cross_seed2": "Learned search with second-seed value"}
LABELS = {**AGENT_LABELS, **EXTRA_LABELS}
CHECKPOINT_PATTERN = re.compile(r"it_(\d+)\.pt$")


def games_path(out):
    """Return the path of the games CSV inside an output folder."""
    return Path(out) / "games.csv"


def openings_path(out):
    """Return the path of the openings CSV inside an output folder."""
    return Path(out) / "openings.csv"


def latest_checkpoint(run_dir):
    """Return the checkpoint file with the highest iteration number in a run folder, or None."""
    found = [(int(m.group(1)), p) for p in Path(run_dir).glob("it_*.pt") if (m := CHECKPOINT_PATTERN.search(p.name))]
    return max(found)[1] if found else None


def repair_games_csv(path):
    """Cut a partly written last row off the games CSV and return how many bytes were removed."""
    if not path.exists():
        return 0
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return 0
    cut = data.rfind(b"\n") + 1
    path.write_bytes(data[:cut])
    return len(data) - cut


def played_keys(path):
    """Return the (pairing, opening, black) keys of all complete rows in the games CSV."""
    keys = set()
    if not path.exists():
        return keys
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if any(row.get(column) is None for column in GAME_COLUMNS):
                continue
            keys.add((row["pairing"], int(row["opening_id"]), row["black"]))
    return keys


def played_count(path, pairings):
    """Return how many games in the games CSV belong to the given pairings."""
    names = {f"{a}_vs_{b}" for a, b in pairings}
    return sum(1 for key in played_keys(path) if key[0] in names)


def round_robin_pairings():
    """Return every two-agent combination of the labelled agents for a round robin."""
    return list(itertools.combinations(AGENT_LABELS, 2))


def learned_pairings():
    """Return the round robin pairings that include the learned agent."""
    return [pair for pair in round_robin_pairings() if "learned" in pair]


def opening_counts(path, pairings):
    """Return, for each opening, how many games of the pairings it already has."""
    names = {f"{a}_vs_{b}" for a, b in pairings}
    counts = {}
    for key in played_keys(path):
        if key[0] in names:
            counts[key[1]] = counts.get(key[1], 0) + 1
    return counts


def completed_openings(path, pairings):
    """Return how many openings have every game played for the given pairings."""
    need = 2 * len(pairings)
    return sum(1 for count in opening_counts(path, pairings).values() if count >= need)


def partial_openings(path, pairings):
    """Return how many openings have some, but not all, games played for the pairings."""
    need = 2 * len(pairings)
    return sum(1 for count in opening_counts(path, pairings).values() if 0 < count < need)


def build_agents(checkpoint, c_puct=C_PUCT):
    """Return the named baseline and learned agents, plus the loaded network."""
    net = load_net(checkpoint, "cpu")
    agents = [RandomAgent(), GreedyAgent(), MctsAgent(), AlphaBetaAgent(disc_difference, "ab_disc"),
              AlphaBetaAgent(square_weights, "ab_square"), AlphaBetaAgent(mobility_corners, "ab_mobility"),
              PuctAgent(net, c_puct=c_puct)]
    agents = {agent.name: agent for agent in agents}
    assert list(agents) == list(AGENT_LABELS)
    return agents, net


def e3_value(state):
    """Return the mobility and corners score for the side to move in a state."""
    return mobility_corners(state, state.to_move)


def head_value(net):
    """Return a state evaluator that reads the value head of the given network."""
    def value(state):
        with torch.inference_mode():
            _, values = net(encode(state).unsqueeze(0))
        return float(values[0])
    return value


def ablation_pairings(strongest):
    """Return the four head ablation pairings, each against the learned or strongest agent."""
    return [("value_only", "learned"), ("value_only", strongest), ("policy_only", "learned"),
            ("policy_only", strongest)]


def cross_pairings(with_seed2):
    """Return the cross-inference pairings, with the second-seed pairing only when asked for."""
    return [("cross_e3", "learned")] + ([("cross_seed2", "learned")] if with_seed2 else [])


def opening_list(count):
    """Return the first count of the fixed openings."""
    return make_openings(N_OPENINGS)[:count]


def play_pairings(out, agents, pairings, openings, budget_s, seed, on_game=None, stop=None):
    """Repair the games CSV, then play the pairings and skip the games already in it."""
    path = games_path(out)
    dropped = repair_games_csv(path)
    if dropped:
        LOG.warning("dropped %d bytes of a partly written last row in %s", dropped, path)
    configure_threads()
    run_block(agents, pairings, openings, budget_s, path=path, base_seed=seed, on_game=on_game,
              skip=played_keys(path), stop=stop)


def run_round_robin(out, checkpoint, openings=N_OPENINGS, budget_s=BUDGET_S, on_game=None, stop=None):
    """Play the round robin between all agents and write the openings file."""
    configure_threads()
    agents, _ = build_agents(checkpoint)
    chosen = opening_list(openings)
    save_openings(make_openings(N_OPENINGS), openings_path(out))
    play_pairings(out, agents, round_robin_pairings(), chosen, budget_s, BASE_SEED, on_game, stop)


def run_ablations(out, checkpoint, strongest=None, games=ABLATION_GAMES, budget_s=BUDGET_S, on_game=None,
                  stop=None):
    """Play the head ablation matches and return the strongest handcrafted agent used."""
    configure_threads()
    agents, net = build_agents(checkpoint)
    if strongest is None:
        strongest = strongest_handcrafted(read_games(games_path(out)))
    # Uniform priors leave the search to the value head alone, so this run isolates that head.
    agents["value_only"] = PuctAgent(net, c_puct=C_PUCT, priors="uniform", name="value_only")
    agents["policy_only"] = PuctAgent(net, c_puct=C_PUCT, leaf_value="random_playout", name="policy_only")
    play_pairings(out, agents, ablation_pairings(strongest), opening_list(games // 2), budget_s, ABLATION_SEED,
                  on_game, stop)
    return strongest


def run_cross_inference(out, checkpoint, seed2_checkpoint=None, games=CROSS_GAMES, budget_s=BUDGET_S,
                        on_game=None, stop=None):
    """Play the learned agent against its cross-inference variants, one per value function."""
    configure_threads()
    agents, net = build_agents(checkpoint)
    # Swapping in another value function keeps the same policy, so the match tests only the value estimate.
    agents["cross_e3"] = PuctAgent(net, c_puct=C_PUCT, value_fn=e3_value, name="cross_e3")
    if seed2_checkpoint is not None:
        second = load_net(seed2_checkpoint, "cpu")
        agents["cross_seed2"] = PuctAgent(net, c_puct=C_PUCT, value_fn=head_value(second), name="cross_seed2")
    play_pairings(out, agents, cross_pairings(seed2_checkpoint is not None), opening_list(games // 2), budget_s,
                  CROSS_SEED, on_game, stop)


def main(argv=None):
    """Parse the command line and run the chosen experiment block."""
    parser = argparse.ArgumentParser()
    parser.add_argument("block", choices=["round_robin", "ablations", "cross_inference"])
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--seed2-checkpoint", type=Path, default=None)
    parser.add_argument("--strongest", default=None)
    parser.add_argument("--budget", type=float, default=BUDGET_S)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    checkpoint = args.checkpoint or latest_checkpoint(RUNS_DIR / "v2")
    if args.block == "round_robin":
        run_round_robin(args.out, checkpoint, SMOKE_OPENINGS if args.smoke else N_OPENINGS, args.budget)
    elif args.block == "ablations":
        games = 2 * SMOKE_OPENINGS if args.smoke else ABLATION_GAMES
        run_ablations(args.out, checkpoint, args.strongest, games, args.budget)
    else:
        games = 2 * SMOKE_OPENINGS if args.smoke else CROSS_GAMES
        run_cross_inference(args.out, checkpoint, args.seed2_checkpoint, games, args.budget)


if __name__ == "__main__":
    main()

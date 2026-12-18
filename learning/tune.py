import csv
import itertools
import logging
import random
import sys
import time

import torch

from agents.baselines import RandomAgent
from config import (BASE_SEED, BATCH_SIZE, C_PUCT, CONFIRM_STEPS, L2_LAMBDA, LAMBDAS, LEARNING_RATE, MOMENTUM,
                    PILOT_C_PUCT, PILOT_GAMES, PILOT_ITERATIONS, PILOT_SEED, PILOT_SELFPLAY, PILOT_SIMS, PILOT_STEPS,
                    QUALIFY_MARGIN, ROUND2_BATCHES, ROUND2_MOMENTUM, ROUND2_RATES, ROUND2_SCHEDULES, RUNS_DIR, SCHEDULE,
                    TUNE_BATCHES, TUNE_GAMES, TUNE_MOMENTUM, TUNE_RATES, TUNE_SIMS, TUNE_STEPS, TUNING_CSV,
                    VALIDATION_SHARE)
from experiments.matches import make_openings, timed_choose
from learning.network import OthelloNet, configure_threads
from learning.puct import PuctAgent
from learning.selfplay import generate_games
from learning.train import (Replay, load_net, make_optimizer, pick_device, run_training, split_games, stack_games,
                            train_steps, validation_loss)
from othello.board import BLACK, WHITE, Othello, disc_counts

LOG = logging.getLogger(__name__)
GAME = Othello()

TUNING_COLUMNS = ["momentum", "learning_rate", "schedule", "batch_size", "steps", "validation_loss", "seconds",
                  "kind", "c_puct", "sims", "lam", "pilot_score"]


def build_dataset(games=TUNE_GAMES, sims=TUNE_SIMS, seed=BASE_SEED, cache=None):
    if cache is not None and cache.exists():
        return torch.load(cache)
    configure_threads()
    torch.manual_seed(seed)
    net = OthelloNet().eval()
    data = generate_games(net, games, seed, sims)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, cache)
    return data


def prepare(data, device, seed=BASE_SEED):
    train_games, validation_games = split_games(data, VALIDATION_SHARE, seed)
    return stack_games(train_games, device), stack_games(validation_games, device)


def run_trial(train, validation, momentum, lr, schedule, batch_size, steps=TUNE_STEPS, seed=BASE_SEED,
              l2=L2_LAMBDA):
    device = train[0].device
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    started = time.perf_counter()
    torch.manual_seed(seed)
    net = OthelloNet().to(device)
    start_loss = validation_loss(net, *validation)
    optimizer = make_optimizer(net, lr, momentum, l2)
    replay = Replay()
    replay.add(*train)
    generator = torch.Generator().manual_seed(seed)
    train_steps(net, optimizer, replay, steps, batch_size, generator, lr, schedule)
    loss = validation_loss(net, *validation)
    if not loss == loss or loss > start_loss:
        loss = float("nan")
    return {"momentum": momentum, "learning_rate": lr, "schedule": schedule, "batch_size": batch_size,
            "steps": steps, "validation_loss": loss, "seconds": round(time.perf_counter() - started, 3)}


def migrate(path):
    if not path.exists():
        return
    lines = path.read_text().replace("\r\n", "\n").split("\n")
    if lines[0].split(",") == TUNING_COLUMNS:
        return
    lines[0] = ",".join(TUNING_COLUMNS)
    path.write_text("\n".join(lines), newline="\n")


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TUNING_COLUMNS, restval="")
        if fresh:
            writer.writeheader()
        writer.writerow(row)


def read_rows(path=TUNING_CSV, kind=None):
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    typed = []
    for row in rows:
        row["kind"] = row.get("kind") or "grid"
        if kind is not None and row["kind"] != kind:
            continue
        typed.append({"momentum": float(row["momentum"]), "learning_rate": float(row["learning_rate"]),
                      "schedule": row["schedule"], "batch_size": int(row["batch_size"]), "steps": int(row["steps"]),
                      "validation_loss": float(row["validation_loss"]), "kind": row["kind"],
                      "lam": float(row["lam"]) if row.get("lam") else None})
    return typed


def finite(rows):
    return [r for r in rows if r["validation_loss"] == r["validation_loss"]]


def rank(rows):
    return sorted(finite(rows), key=lambda r: (round(r["validation_loss"], 6), -r["momentum"], r["learning_rate"]))


def pick_winner(rows):
    return rank(rows)[0]


def run_round(train, validation, momenta, rates, batches, schedules, steps=TUNE_STEPS, path=TUNING_CSV,
              seed=BASE_SEED):
    rows = []
    for momentum, lr, batch_size, schedule in itertools.product(momenta, rates, batches, schedules):
        row = run_trial(train, validation, momentum, lr, schedule, batch_size, steps, seed)
        append_row(path, {**row, "kind": "grid"})
        rows.append(row)
        LOG.info("%s", row)
    return rows


def run_grid(train, validation, path=TUNING_CSV, momenta=TUNE_MOMENTUM, rates=TUNE_RATES, batches=TUNE_BATCHES,
             steps=TUNE_STEPS, seed=BASE_SEED, decay_arms=3):
    configure_threads()
    if path.exists():
        path.unlink()
    rows = run_round(train, validation, momenta, rates, batches, ("constant",), steps, path, seed)
    for best in rank(rows)[:decay_arms]:
        row = run_trial(train, validation, best["momentum"], best["learning_rate"], "step_decay",
                        best["batch_size"], steps, seed)
        append_row(path, {**row, "kind": "grid"})
        rows.append(row)
        LOG.info("%s", row)
    return rows


def distinct(rows, count):
    seen, kept = set(), []
    for row in rank(rows):
        key = (row["momentum"], row["learning_rate"], row["schedule"], row["batch_size"])
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return kept[:count]


def confirm(train, validation, candidates, path=TUNING_CSV, steps=CONFIRM_STEPS, seed=BASE_SEED, count=3):
    confirmed = []
    for best in distinct(candidates, count):
        row = run_trial(train, validation, best["momentum"], best["learning_rate"], best["schedule"],
                        best["batch_size"], steps, seed)
        append_row(path, {**row, "kind": "grid"})
        confirmed.append(row)
        LOG.info("confirm %s", row)
    return confirmed


def edge_status(row, rates, batches):
    return {"largest_rate": row["learning_rate"] == max(rates), "smallest_batch": row["batch_size"] == min(batches)}


def choose_optimizer(train, validation, candidates, path=TUNING_CSV, seed=BASE_SEED):
    confirmed = confirm(train, validation, candidates, path, seed=seed)
    fallback = not finite(confirmed)
    winner = rank(candidates)[0] if fallback else pick_winner(confirmed)
    rates, batches = ROUND2_RATES, ROUND2_BATCHES
    edges = edge_status(winner, rates, batches)
    if edges["largest_rate"] or edges["smallest_batch"]:
        extra = []
        if edges["largest_rate"]:
            extra += run_round(train, validation, ROUND2_MOMENTUM, (0.8,), ROUND2_BATCHES, ROUND2_SCHEDULES,
                               TUNE_STEPS, path, seed)
        if edges["smallest_batch"]:
            extra += run_round(train, validation, ROUND2_MOMENTUM, ROUND2_RATES, (32,), ROUND2_SCHEDULES,
                               TUNE_STEPS, path, seed)
        candidates = candidates + extra
        confirmed += confirm(train, validation, extra, path, seed=seed)
        fallback = not finite(confirmed)
        winner = rank(candidates)[0] if fallback else pick_winner(confirmed)
        rates = ROUND2_RATES + ((0.8,) if edges["largest_rate"] else ())
        batches = ROUND2_BATCHES + ((32,) if edges["smallest_batch"] else ())
        edges = edge_status(winner, rates, batches)
    return {"winner": winner, "edges": edges, "rates": rates, "batches": batches, "fallback": fallback}


def refine(train, validation, path=TUNING_CSV, seed=BASE_SEED):
    configure_threads()
    round_one = read_rows(path, "grid")
    round_two = run_round(train, validation, ROUND2_MOMENTUM, ROUND2_RATES, ROUND2_BATCHES, ROUND2_SCHEDULES,
                          TUNE_STEPS, path, seed)
    return choose_optimizer(train, validation, round_one + round_two, path, seed)


def resume(train, validation, path=TUNING_CSV, seed=BASE_SEED):
    configure_threads()
    candidates = [r for r in read_rows(path, "grid") if r["steps"] == TUNE_STEPS]
    return choose_optimizer(train, validation, candidates, path, seed)


def run_lambda(train, validation, winner, path=TUNING_CSV, lams=LAMBDAS, steps=CONFIRM_STEPS, seed=BASE_SEED):
    rows = []
    for lam in lams:
        row = run_trial(train, validation, winner["momentum"], winner["learning_rate"], winner["schedule"],
                        winner["batch_size"], steps, seed, l2=lam)
        append_row(path, {**row, "kind": "lambda", "lam": lam})
        rows.append({**row, "lam": lam})
        LOG.info("lambda %s", row)
    best = sorted(finite(rows), key=lambda r: (round(r["validation_loss"], 6), -r["lam"]))[0]
    return best, rows


def score_against_random(net, openings, budget_s, seed, c_puct=C_PUCT):
    agent = PuctAgent(net, c_puct=c_puct)
    opponent = RandomAgent()
    configure_threads()
    scores = []
    for index, opening in enumerate(openings):
        learned_color = BLACK if index % 2 == 0 else WHITE
        rng = random.Random(seed + index)
        state = GAME.initial
        for square in opening:
            state = GAME.result(state, square)
        while GAME.actions(state):
            mover = agent if state.to_move == learned_color else opponent
            square, _ = timed_choose(mover, state, budget_s, rng)
            state = GAME.result(state, square)
        black, white = disc_counts(state.board)
        margin = (black - white) * learned_color
        scores.append(1.0 if margin > 0 else 0.5 if margin == 0 else 0.0)
    return sum(scores) / len(scores)


def pilot_trial(settings, c_puct, sims, lam, path=TUNING_CSV, budget_s=0.1, seed=BASE_SEED):
    started = time.perf_counter()
    name = f"tune_c{c_puct}_s{sims}"
    rows = run_training(run=name, iterations=settings["iterations"], games=settings["games"],
                        steps=settings["steps"], sims=sims, lr=settings["learning_rate"],
                        momentum=settings["momentum"], batch_size=settings["batch_size"],
                        schedule=settings["schedule"], c_puct=c_puct, seed=seed, l2=lam,
                        log_path=RUNS_DIR / "tune_pilots_log.csv", info_path=RUNS_DIR / "tune_pilots_info.json")
    net = load_net(RUNS_DIR / name / f"it_{settings['iterations']}.pt", "cpu")
    score = score_against_random(net, make_openings(PILOT_GAMES, PILOT_SEED), budget_s, PILOT_SEED, c_puct)
    row = {"momentum": settings["momentum"], "learning_rate": settings["learning_rate"],
           "schedule": settings["schedule"], "batch_size": settings["batch_size"],
           "steps": settings["iterations"] * settings["steps"], "validation_loss": rows[-1]["validation_loss"],
           "seconds": round(time.perf_counter() - started, 1), "kind": "pilot", "c_puct": c_puct, "sims": sims,
           "lam": lam, "pilot_score": score}
    append_row(path, row)
    LOG.info("pilot %s", row)
    return row


def choose_value(rows, reference, key):
    base = next(r for r in rows if r[key] == reference)
    qualified = [r for r in rows if r[key] != reference and r["pilot_score"] >= base["pilot_score"] + QUALIFY_MARGIN - 1e-9]
    if not qualified:
        return reference
    best = max(r["pilot_score"] for r in qualified)
    return min(r[key] for r in qualified if r["pilot_score"] == best)


def run_pilots(settings, lam, reference_c=3.0, reference_sims=100, path=TUNING_CSV):
    rows = [pilot_trial(settings, c, reference_sims, lam, path) for c in PILOT_C_PUCT]
    c_puct = choose_value(rows, reference_c, "c_puct")
    base = next(r for r in rows if r["c_puct"] == c_puct)
    sims_rows = [base] + [pilot_trial(settings, c_puct, s, lam, path) for s in PILOT_SIMS]
    sims = choose_value(sims_rows, reference_sims, "sims")
    return {"c_puct": c_puct, "sims": sims, "rows": rows + sims_rows[1:]}


def main(stage="round1"):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = pick_device()
    data = build_dataset(cache=RUNS_DIR / "tune_dataset.pt")
    train, validation = prepare(data, device)
    if stage == "round1":
        rows = run_grid(train, validation)
        LOG.info("winner %s", pick_winner(rows))
    elif stage == "refine":
        migrate(TUNING_CSV)
        LOG.info("%s", refine(train, validation))
    elif stage == "confirm":
        LOG.info("%s", resume(train, validation))
    elif stage == "pilots":
        settings = {"iterations": PILOT_ITERATIONS, "games": PILOT_SELFPLAY, "steps": PILOT_STEPS, "learning_rate": LEARNING_RATE,
                    "momentum": MOMENTUM, "batch_size": BATCH_SIZE, "schedule": SCHEDULE}
        result = run_pilots(settings, L2_LAMBDA)
        LOG.info("pilots %s", {k: v for k, v in result.items() if k != "rows"})
    elif stage == "lambda":
        confirmed = [r for r in read_rows(TUNING_CSV, "grid") if r["steps"] == CONFIRM_STEPS]
        best, _ = run_lambda(train, validation, pick_winner(confirmed))
        LOG.info("lambda %s", best)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "round1")

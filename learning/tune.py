import csv
import itertools
import json
import logging
import random
import sys
import time

import torch

from agents.baselines import RandomAgent
from config import (BASE_SEED, BATCH_SIZE, C_PUCT, CONFIRM_STEPS, L2_LAMBDA, LAMBDAS, LEARNING_RATE, MOMENTUM,
                    PILOT_C_PUCT, PILOT_GAMES, PILOT_ITERATIONS, PILOT_SEED, PILOT_SELFPLAY, PILOT_SIMS, PILOT_STEPS,
                    QUALIFY_MARGIN, ROUND2_BATCHES, ROUND2_MOMENTUM, ROUND2_RATES, ROUND2_SCHEDULES, RUNS_DIR, SCHEDULE,
                    STEPS, WORKERS,
                    TUNE_BATCHES, TUNE_GAMES, TUNE_MOMENTUM, TUNE_RATES, TUNE_SIMS, TUNE_STEPS, TUNING_CSV,
                    VALIDATION_SHARE)
from experiments.matches import make_openings, timed_choose
from learning.network import OthelloNet, configure_threads
from learning.puct import PuctAgent
from learning.selfplay import generate_games
from learning.train import (Replay, is_alive, liveness, load_net, make_optimizer, pick_device, run_training,
                            split_games, stack_games, train_steps, validation_loss)
from othello.board import BLACK, WHITE, Othello, disc_counts

LOG = logging.getLogger(__name__)
GAME = Othello()

TUNING_COLUMNS = ["momentum", "learning_rate", "schedule", "batch_size", "steps", "validation_loss", "seconds",
                  "kind", "c_puct", "sims", "lam", "pilot_score", "value_std", "logit_std", "alive"]


def build_dataset(games=TUNE_GAMES, sims=TUNE_SIMS, seed=BASE_SEED, cache=None, net=None):
    """Return self-play games from the cache if present, else generate and cache them."""
    if cache is not None and cache.exists():
        return torch.load(cache)
    configure_threads()
    torch.manual_seed(seed)
    net = OthelloNet().eval() if net is None else net.eval()
    data = generate_games(net, games, seed, sims)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, cache)
    return data


def prepare(data, device, seed=BASE_SEED):
    """Split self-play games into training and validation sets stacked on the device."""
    train_games, validation_games = split_games(data, VALIDATION_SHARE, seed)
    return stack_games(train_games, device), stack_games(validation_games, device)


def run_trial(train, validation, momentum, lr, schedule, batch_size, steps=TUNE_STEPS, seed=BASE_SEED,
              l2=L2_LAMBDA):
    """Train a fresh network with one setting and return its metrics as a dict."""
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
    # A trial that diverged or ended above its starting loss did not learn, so it is marked NaN and never ranked.
    if not loss == loss or loss > start_loss:
        loss = float("nan")
    stats = liveness(net)
    return {"momentum": momentum, "learning_rate": lr, "schedule": schedule, "batch_size": batch_size,
            "steps": steps, "validation_loss": loss, "seconds": round(time.perf_counter() - started, 3),
            "value_std": round(stats["value_std"], 5), "logit_std": round(stats["logit_std"], 5),
            "alive": is_alive(stats)}


def migrate(path):
    """Rewrite the tuning CSV header to the current column names when it differs."""
    if not path.exists():
        return
    lines = path.read_text().replace("\r\n", "\n").split("\n")
    if lines[0].split(",") == TUNING_COLUMNS:
        return
    lines[0] = ",".join(TUNING_COLUMNS)
    path.write_text("\n".join(lines), newline="\n")


def append_row(path, row):
    """Append one trial row to the tuning CSV, writing a header if the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TUNING_COLUMNS, restval="")
        if fresh:
            writer.writeheader()
        writer.writerow(row)


def read_rows(path=TUNING_CSV, kind=None):
    """Read tuning CSV rows of one kind, or all kinds, with numeric fields parsed."""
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
                      "lam": float(row["lam"]) if row.get("lam") else None,
                      "alive": row.get("alive") in (None, "", "True")})
    return typed


def finite(rows):
    """Return the rows whose validation loss is not NaN and whose network is alive."""
    # A collapsed network can post a good loss, so rows marked not alive are dropped before ranking.
    return [r for r in rows if r["validation_loss"] == r["validation_loss"] and r.get("alive", True)]


def rank(rows):
    """Return finite rows sorted best first by loss, then higher momentum and lower rate."""
    return sorted(finite(rows), key=lambda r: (round(r["validation_loss"], 6), -r["momentum"], r["learning_rate"]))


def pick_winner(rows):
    """Return the best finite row by validation loss, momentum and learning rate."""
    return rank(rows)[0]


def run_round(train, validation, momenta, rates, batches, schedules, steps=TUNE_STEPS, path=TUNING_CSV,
              seed=BASE_SEED, kind="grid"):
    """Run one trial per setting in the product of the given values and append each row to the CSV."""
    rows = []
    for momentum, lr, batch_size, schedule in itertools.product(momenta, rates, batches, schedules):
        row = run_trial(train, validation, momentum, lr, schedule, batch_size, steps, seed)
        append_row(path, {**row, "kind": kind})
        rows.append(row)
        LOG.info("%s", row)
    return rows


def run_grid(train, validation, path=TUNING_CSV, momenta=TUNE_MOMENTUM, rates=TUNE_RATES, batches=TUNE_BATCHES,
             steps=TUNE_STEPS, seed=BASE_SEED, decay_arms=3):
    """Restart the tuning CSV, run the first grid, then retry its top settings with step decay."""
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
    """Return up to count best-ranked rows with unique momentum, rate, schedule and batch size."""
    seen, kept = set(), []
    for row in rank(rows):
        key = (row["momentum"], row["learning_rate"], row["schedule"], row["batch_size"])
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return kept[:count]


def confirm(train, validation, candidates, path=TUNING_CSV, steps=CONFIRM_STEPS, seed=BASE_SEED, count=3,
            kind="grid"):
    """Re-run the best distinct settings for more steps and append each row."""
    confirmed = []
    for best in distinct(candidates, count):
        row = run_trial(train, validation, best["momentum"], best["learning_rate"], best["schedule"],
                        best["batch_size"], steps, seed)
        append_row(path, {**row, "kind": kind})
        confirmed.append(row)
        LOG.info("confirm %s", row)
    return confirmed


def run_grid2(train, validation, path=TUNING_CSV, seed=BASE_SEED, kind="grid2"):
    """Run the second grid, confirm its top settings, and return rows, winner and runner-up."""
    configure_threads()
    rows = run_round(train, validation, TUNE_MOMENTUM, TUNE_RATES, TUNE_BATCHES, ("constant",), TUNE_STEPS, path,
                     seed, kind)
    for best in rank(rows)[:3]:
        row = run_trial(train, validation, best["momentum"], best["learning_rate"], "step_decay",
                        best["batch_size"], TUNE_STEPS, seed)
        append_row(path, {**row, "kind": kind})
        rows.append(row)
        LOG.info("%s", row)
    confirmed = confirm(train, validation, rows, path, seed=seed, kind=kind)
    ranked = rank(confirmed)
    winner = ranked[0] if ranked else None
    runner_up = ranked[1] if len(ranked) > 1 else (fallback_runner_up(rows, confirmed, winner) if winner else None)
    return {"rows": rows, "confirmed": confirmed, "winner": winner, "runner_up": runner_up}


def setting_key(row):
    """Return the tuple that identifies one optimizer setting."""
    return (row["momentum"], row["learning_rate"], row["schedule"], row["batch_size"])


def fallback_runner_up(rows, confirmed, winner):
    """Return the best full-length row that is neither the winner nor a dead setting, or None."""
    dead = {setting_key(r) for r in confirmed if not r.get("alive", True)}
    for row in distinct([r for r in rows if r["steps"] == TUNE_STEPS], len(rows)):
        if setting_key(row) != setting_key(winner) and setting_key(row) not in dead:
            return row
    return None


def edge_status(row, rates, batches):
    """Report whether the winner sits at the largest rate or the smallest batch of the grid."""
    return {"largest_rate": row["learning_rate"] == max(rates), "smallest_batch": row["batch_size"] == min(batches)}


def choose_optimizer(train, validation, candidates, path=TUNING_CSV, seed=BASE_SEED):
    """Confirm candidates, widen the grid if the winner sits on an edge, and return the choice."""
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
    """Run the second round and choose the optimizer from both rounds of rows."""
    configure_threads()
    round_one = read_rows(path, "grid")
    round_two = run_round(train, validation, ROUND2_MOMENTUM, ROUND2_RATES, ROUND2_BATCHES, ROUND2_SCHEDULES,
                          TUNE_STEPS, path, seed)
    return choose_optimizer(train, validation, round_one + round_two, path, seed)


def resume(train, validation, path=TUNING_CSV, seed=BASE_SEED):
    """Choose the optimizer from the first-round rows already in the CSV."""
    configure_threads()
    candidates = [r for r in read_rows(path, "grid") if r["steps"] == TUNE_STEPS]
    return choose_optimizer(train, validation, candidates, path, seed)


def run_lambda(train, validation, winner, path=TUNING_CSV, lams=LAMBDAS, steps=CONFIRM_STEPS, seed=BASE_SEED,
               kind="lambda"):
    """Train one network per L2 weight and return the best finite row with all rows."""
    rows = []
    for lam in lams:
        row = run_trial(train, validation, winner["momentum"], winner["learning_rate"], winner["schedule"],
                        winner["batch_size"], steps, seed, l2=lam)
        append_row(path, {**row, "kind": kind, "lam": lam})
        rows.append({**row, "lam": lam})
        LOG.info("lambda %s", row)
    best = sorted(finite(rows), key=lambda r: (round(r["validation_loss"], 6), -r["lam"]))[0]
    return best, rows


def score_against_random(net, openings, budget_s, seed, c_puct=C_PUCT):
    """Return the mean score of the learned network against Random over the openings."""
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
    """Train a short pilot run with one c_puct and sims setting and score it against Random."""
    started = time.perf_counter()
    name = f"tune_c{c_puct}_s{sims}"
    rows = run_training(run=name, iterations=settings["iterations"], games=settings["games"],
                        steps=settings["steps"], sims=sims, lr=settings["learning_rate"],
                        momentum=settings["momentum"], batch_size=settings["batch_size"],
                        schedule=settings["schedule"], c_puct=c_puct, seed=seed, l2=lam,
                        log_path=RUNS_DIR / "tune_pilots_log.csv", info_path=RUNS_DIR / "tune_pilots_info.json",
                        liveness_patience=None, workers=WORKERS)
    net = load_net(RUNS_DIR / name / f"it_{settings['iterations']}.pt", "cpu")
    # Loss alone does not show playing strength, so each pilot network plays fixed openings against Random.
    score = score_against_random(net, make_openings(PILOT_GAMES, PILOT_SEED), budget_s, PILOT_SEED, c_puct)
    row = {"momentum": settings["momentum"], "learning_rate": settings["learning_rate"],
           "schedule": settings["schedule"], "batch_size": settings["batch_size"],
           "steps": settings["iterations"] * settings["steps"], "validation_loss": rows[-1]["validation_loss"],
           "seconds": round(time.perf_counter() - started, 1), "kind": "pilot", "c_puct": c_puct, "sims": sims,
           "lam": lam, "pilot_score": score, "value_std": rows[-1]["value_std"], "logit_std": rows[-1]["logit_std"],
           "alive": is_alive(rows[-1])}
    append_row(path, row)
    LOG.info("pilot %s", row)
    return row


def choose_value(rows, reference, key):
    """Return the value with the best qualifying pilot score, or the reference if none."""
    base = next(r for r in rows if r[key] == reference)
    qualified = [r for r in rows if r[key] != reference and r.get("alive", True)
                 and r["pilot_score"] >= base["pilot_score"] + QUALIFY_MARGIN - 1e-9]
    if not qualified:
        return reference
    best = max(r["pilot_score"] for r in qualified)
    return min(r[key] for r in qualified if r["pilot_score"] == best)


def run_pilots(settings, lam, reference_c=3.0, reference_sims=100, path=TUNING_CSV):
    """Pick c_puct and then sims from pilot runs, keeping the reference unless a setting qualifies."""
    rows = [pilot_trial(settings, c, reference_sims, lam, path) for c in PILOT_C_PUCT]
    c_puct = choose_value(rows, reference_c, "c_puct")
    base = next(r for r in rows if r["c_puct"] == c_puct)
    sims_rows = [base] + [pilot_trial(settings, c_puct, s, lam, path) for s in PILOT_SIMS]
    sims = choose_value(sims_rows, reference_sims, "sims")
    return {"c_puct": c_puct, "sims": sims, "rows": rows + sims_rows[1:]}


def run_veto(candidate, init_checkpoint, name, path=TUNING_CSV, iterations=3, games=40, steps=STEPS,
             sims=100, c_puct=3.0, seed=BASE_SEED, l2=L2_LAMBDA):
    """Continue the live pilot network with one candidate setting and record whether it stays alive."""
    started = time.perf_counter()
    rows = run_training(run=name, iterations=iterations, games=games, steps=steps, sims=sims,
                        lr=candidate["learning_rate"], momentum=candidate["momentum"],
                        batch_size=candidate["batch_size"], schedule=candidate["schedule"], c_puct=c_puct, seed=seed,
                        l2=l2, log_path=RUNS_DIR / "tune_veto_log.csv", info_path=RUNS_DIR / "tune_veto_info.json",
                        liveness_patience=None, init_checkpoint=init_checkpoint, workers=WORKERS)
    alive = all(is_alive(r) for r in rows)
    row = {"momentum": candidate["momentum"], "learning_rate": candidate["learning_rate"],
           "schedule": candidate["schedule"], "batch_size": candidate["batch_size"], "steps": iterations * steps,
           "validation_loss": rows[-1]["validation_loss"], "seconds": round(time.perf_counter() - started, 1),
           "kind": "veto", "sims": sims, "c_puct": c_puct, "value_std": min(r["value_std"] for r in rows),
           "logit_std": min(r["logit_std"] for r in rows), "alive": alive}
    append_row(path, row)
    LOG.info("veto %s", row)
    return row, rows


def choose_after_veto(winner, runner_up, winner_alive, runner_alive):
    """Return the winner if it is alive, else the runner-up if alive, else None."""
    if winner_alive:
        return winner
    return runner_up if runner_up is not None and runner_alive else None


def load_state(path):
    """Read the retune state file, or an empty dict when it does not exist."""
    return json.loads(path.read_text()) if path.exists() else {}


def save_state(path, state):
    """Write the retune state to its JSON file."""
    path.write_text(json.dumps(state, indent=2))


def clean(row):
    """Keep only the fields of a trial row that the retune state stores."""
    return {k: v for k, v in row.items() if k in ("momentum", "learning_rate", "schedule", "batch_size", "steps",
                                                    "validation_loss", "value_std", "logit_std", "alive", "lam")}


def retune(stage, state_path=RUNS_DIR / "tune2.json", pilot_checkpoint=RUNS_DIR / "pilot" / "it_4.pt"):
    """Run one stage of the second tuning pass on live networks and save its state."""
    state = load_state(state_path)
    migrate(TUNING_CSV)
    if stage == "grid2":
        pilot = load_net(pilot_checkpoint, "cpu")
        LOG.info("dataset 2 comes from the live pilot network %s, liveness %s", pilot_checkpoint, liveness(pilot))
        data = build_dataset(cache=RUNS_DIR / "tune_dataset2.pt", net=pilot)
        train, validation = prepare(data, pick_device())
        result = run_grid2(train, validation)
        state["grid2"] = {"winner": clean(result["winner"]),
                          "runner_up": clean(result["runner_up"]) if result["runner_up"] else None,
                          "confirmed": [clean(r) for r in result["confirmed"]]}
    elif stage == "runner_up":
        rows = read_rows(TUNING_CSV, "grid2")
        confirmed = [r for r in rows if r["steps"] == CONFIRM_STEPS]
        runner = fallback_runner_up(rows, confirmed, state["grid2"]["winner"])
        state["grid2"]["runner_up"] = clean(runner) if runner else None
    elif stage == "veto":
        grid = state["grid2"]
        out = {}
        for label in ("winner", "runner_up"):
            if grid[label] is None:
                out[label] = None
                continue
            row, rows = run_veto(grid[label], pilot_checkpoint, f"veto_{label}")
            out[label] = {"alive": row["alive"], "rows": rows}
        chosen = choose_after_veto(grid["winner"], grid["runner_up"], bool(out["winner"] and out["winner"]["alive"]),
                                   bool(out["runner_up"] and out["runner_up"]["alive"]))
        state["veto"] = {"winner_alive": out["winner"]["alive"] if out["winner"] else None,
                         "runner_up_alive": out["runner_up"]["alive"] if out["runner_up"] else None,
                         "chosen": chosen}
        LOG.info("veto result %s", state["veto"])
    elif stage == "lambda":
        data = build_dataset(cache=RUNS_DIR / "tune_dataset2.pt")
        train, validation = prepare(data, pick_device())
        best, rows = run_lambda(train, validation, state["veto"]["chosen"], kind="lambda2")
        state["lambda"] = {"best": clean(best), "rows": [clean(r) for r in rows]}
    elif stage == "pilots":
        chosen = state["veto"]["chosen"]
        settings = {"iterations": PILOT_ITERATIONS, "games": PILOT_SELFPLAY, "steps": PILOT_STEPS,
                    "learning_rate": chosen["learning_rate"], "momentum": chosen["momentum"],
                    "batch_size": chosen["batch_size"], "schedule": chosen["schedule"]}
        result = run_pilots(settings, state["lambda"]["best"]["lam"])
        state["pilots"] = {"c_puct": result["c_puct"], "sims": result["sims"],
                           "rows": [{k: r[k] for k in ("c_puct", "sims", "validation_loss", "pilot_score", "alive",
                                                       "value_std", "logit_std")} for r in result["rows"]]}
    save_state(state_path, state)
    LOG.info("%s done: %s", stage, state.get(stage if stage != "grid2" else "grid2"))
    return state


def main(stage="round1"):
    """Run one tuning stage from the command line, or retune it when --retune is passed."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if stage in ("grid2", "runner_up", "veto", "lambda", "pilots") and "--retune" in sys.argv:
        retune(stage)
        return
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

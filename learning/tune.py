import csv
import itertools
import logging
import time

import torch

from config import (BASE_SEED, RUNS_DIR, TORCH_THREADS, TUNE_BATCHES, TUNE_GAMES, TUNE_MOMENTUM, TUNE_RATES, TUNE_SIMS,
                    TUNE_STEPS, TUNING_CSV, VALIDATION_SHARE)
from learning.network import OthelloNet
from learning.selfplay import generate_games
from learning.train import Replay, make_optimizer, pick_device, split_games, stack_games, train_steps, validation_loss

LOG = logging.getLogger(__name__)

TUNING_COLUMNS = ["momentum", "learning_rate", "schedule", "batch_size", "steps", "validation_loss", "seconds"]


def build_dataset(games=TUNE_GAMES, sims=TUNE_SIMS, seed=BASE_SEED, cache=None):
    if cache is not None and cache.exists():
        return torch.load(cache)
    torch.set_num_threads(TORCH_THREADS)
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


def run_trial(train, validation, momentum, lr, schedule, batch_size, steps=TUNE_STEPS, seed=BASE_SEED):
    device = train[0].device
    started = time.perf_counter()
    torch.manual_seed(seed)
    net = OthelloNet().to(device)
    optimizer = make_optimizer(net, lr, momentum)
    replay = Replay()
    replay.add(*train)
    generator = torch.Generator().manual_seed(seed)
    train_steps(net, optimizer, replay, steps, batch_size, generator, lr, schedule)
    loss = validation_loss(net, *validation)
    return {"momentum": momentum, "learning_rate": lr, "schedule": schedule, "batch_size": batch_size,
            "steps": steps, "validation_loss": loss, "seconds": round(time.perf_counter() - started, 3)}


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TUNING_COLUMNS)
        if fresh:
            writer.writeheader()
        writer.writerow(row)


def rank(rows):
    return sorted(rows, key=lambda r: (round(r["validation_loss"], 6), -r["momentum"], r["learning_rate"]))


def pick_winner(rows):
    return rank(rows)[0]


def run_grid(train, validation, path=TUNING_CSV, momenta=TUNE_MOMENTUM, rates=TUNE_RATES, batches=TUNE_BATCHES,
             steps=TUNE_STEPS, seed=BASE_SEED, decay_arms=3):
    if path.exists():
        path.unlink()
    rows = []
    for momentum, lr, batch_size in itertools.product(momenta, rates, batches):
        row = run_trial(train, validation, momentum, lr, "constant", batch_size, steps, seed)
        append_row(path, row)
        rows.append(row)
        LOG.info("%s", row)
    for best in rank(rows)[:decay_arms]:
        row = run_trial(train, validation, best["momentum"], best["learning_rate"], "step_decay",
                        best["batch_size"], steps, seed)
        append_row(path, row)
        rows.append(row)
        LOG.info("%s", row)
    return rows


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = pick_device()
    data = build_dataset(cache=RUNS_DIR / "tune_dataset.pt")
    train, validation = prepare(data, device)
    rows = run_grid(train, validation)
    LOG.info("winner %s", pick_winner(rows))


if __name__ == "__main__":
    main()

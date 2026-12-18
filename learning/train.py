import argparse
import copy
import csv
import functools
import json
import logging
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

import config
from config import (BASE_SEED, BATCH_SIZE, C_PUCT, GAMES, ITERATIONS, L2_LAMBDA, LEARNING_RATE, LIVE_LOGIT_STD,
                    LIVE_PATIENCE, LIVE_VALUE_STD, MOMENTUM, PROBE_POSITIONS, PROBE_SEED, RUN_INFO, RUNS_DIR, SCHEDULE,
                    SIMS, STEPS, TRAINING_CSV, VALIDATION_SHARE, WINDOW, WORKERS)
from learning.network import OthelloNet, configure_threads, encode
from learning.selfplay import SelfPlayPool, generate_games
from othello.board import Othello

LOG = logging.getLogger(__name__)
GAME = Othello()

OLD_TRAINING_COLUMNS = ["run", "iteration", "games", "positions", "train_loss", "validation_loss", "seconds"]
TRAINING_COLUMNS = OLD_TRAINING_COLUMNS + ["value_std", "logit_std"]


class DeadNetworkError(RuntimeError):
    """Raised when a training run stops because the network gives near-constant output."""


def pick_device():
    """Return cuda when a GPU is available, otherwise cpu."""
    return "cuda" if torch.cuda.is_available() else "cpu"


@functools.lru_cache(maxsize=None)
def probe_planes(count=PROBE_POSITIONS, seed=PROBE_SEED):
    """Return encoded planes for a fixed set of sampled Othello positions, cached per arguments."""
    rng = random.Random(seed)
    seen, states = set(), []
    while len(states) < count:
        state = GAME.initial
        while GAME.actions(state) and len(states) < count:
            key = (state.board, state.to_move)
            if key not in seen and rng.random() < 0.2:
                seen.add(key)
                states.append(state)
            state = GAME.result(state, rng.choice(GAME.actions(state)))
    return torch.stack([encode(state) for state in states])


def liveness(net, probe=None):
    """Return the value and logit spread on probe positions, measured in eval mode."""
    probe = probe_planes() if probe is None else probe
    device = next(net.parameters()).device
    was_training = net.training
    net.eval()
    with torch.no_grad():
        logits, value = net(probe.to(device))
    net.train(was_training)
    return {"value_std": float(value.std()), "logit_std": float(logits.std(dim=0).mean())}


def is_alive(stats, value_floor=LIVE_VALUE_STD, logit_floor=LIVE_LOGIT_STD):
    """Return True when both spreads reach their floors, so the network is not collapsed."""
    # A collapsed network gives nearly the same value and logits everywhere, so low spread on fixed
    # probes flags it.
    return stats["value_std"] >= value_floor and stats["logit_std"] >= logit_floor


def split_games(games, share=VALIDATION_SHARE, seed=BASE_SEED):
    """Split games into training and held-out validation lists with a seeded shuffle."""
    count = max(1, round(len(games) * share)) if len(games) >= 2 else 0
    order = random.Random(seed).sample(range(len(games)), len(games))
    held_out = set(order[:count])
    train = [g for i, g in enumerate(games) if i not in held_out]
    validation = [g for i, g in enumerate(games) if i in held_out]
    return train, validation


def stack_games(games, device="cpu"):
    """Concatenate the planes, policy targets and outcomes of games onto a device."""
    return (torch.cat([g["planes"] for g in games]).to(device), torch.cat([g["pi"] for g in games]).to(device),
            torch.cat([g["z"] for g in games]).to(device))


def data_loss(net, planes, pi, z):
    """Return value MSE and legal-move-masked policy cross-entropy for a batch."""
    logits, value = net(planes)
    legal = planes[:, 2].reshape(planes.shape[0], -1) > 0.5
    log_policy = torch.log_softmax(logits.masked_fill(~legal, -1e9), dim=1)
    # The policy target is a search visit distribution, so cross-entropy against it trains the policy head.
    policy_loss = -(pi * log_policy).sum(dim=1).mean()
    value_loss = ((z - value) ** 2).mean()
    return value_loss, policy_loss


def validation_loss(net, planes, pi, z, chunk=1024):
    """Return the mean combined loss over all positions, computed in chunks in eval mode."""
    was_training = net.training
    net.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, planes.shape[0], chunk):
            part = slice(start, start + chunk)
            value_loss, policy_loss = data_loss(net, planes[part], pi[part], z[part])
            total += float(value_loss + policy_loss) * planes[part].shape[0]
    net.train(was_training)
    return total / planes.shape[0]


def learning_rate(step, total_steps, base, schedule):
    """Return the learning rate for a step, with tenfold cuts at 50 and 80 percent under step decay."""
    if schedule == "step_decay":
        if step >= 0.8 * total_steps:
            return base * 0.01
        if step >= 0.5 * total_steps:
            return base * 0.1
    return base


class Replay:
    """Buffer of training positions that keeps only the newest window entries when one is set."""
    def __init__(self, window=None):
        self.window = window
        self.planes = None
        self.pi = None
        self.z = None

    def __len__(self):
        return 0 if self.planes is None else self.planes.shape[0]

    def add(self, planes, pi, z):
        """Append new positions to the buffer and drop the oldest beyond the window size."""
        if self.planes is None:
            self.planes, self.pi, self.z = planes, pi, z
        else:
            self.planes = torch.cat([self.planes, planes])
            self.pi = torch.cat([self.pi, pi])
            self.z = torch.cat([self.z, z])
        if self.window is not None and len(self) > self.window:
            self.planes = self.planes[-self.window:]
            self.pi = self.pi[-self.window:]
            self.z = self.z[-self.window:]

    def sample(self, batch_size, generator):
        """Return a random batch of planes, policy targets and outcomes, drawn with replacement."""
        index = torch.randint(len(self), (batch_size,), generator=generator).to(self.planes.device)
        return self.planes[index], self.pi[index], self.z[index]


def make_optimizer(net, lr, momentum, l2=L2_LAMBDA):
    """Return SGD with momentum and weight decay of twice the L2 lambda for the network."""
    return torch.optim.SGD(net.parameters(), lr=lr, momentum=momentum, weight_decay=2 * l2)


def train_steps(net, optimizer, replay, steps, batch_size, generator, base_lr, schedule, step_offset=0,
                total_steps=None):
    """Run training steps on sampled batches and return the mean loss of the steps."""
    total_steps = steps if total_steps is None else total_steps
    net.train()
    running = 0.0
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step_offset + step, total_steps, base_lr, schedule)
        planes, pi, z = replay.sample(batch_size, generator)
        value_loss, policy_loss = data_loss(net, planes, pi, z)
        loss = value_loss + policy_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running += loss.item()
    return running / max(1, steps)


def save_checkpoint(path, net, iteration):
    """Save the state dict with its size and iteration to a file, creating folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    channels = net.stem[0].out_channels
    torch.save({"state_dict": net.state_dict(), "channels": channels, "blocks": len(net.trunk),
                "iteration": iteration}, path)


def load_net(path, device="cpu"):
    """Load a checkpoint and return its network in eval mode on the given device."""
    data = torch.load(path, map_location=device)
    net = OthelloNet(data["channels"], data["blocks"])
    net.load_state_dict(data["state_dict"])
    return net.to(device).eval()


def commit_id():
    """Return the current git commit hash, or unknown when git cannot be queried."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.PROJECT_DIR, capture_output=True, text=True,
                             check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def tree_is_dirty():
    """Return True when git reports uncommitted changes, or when git cannot be queried."""
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=config.PROJECT_DIR, capture_output=True, text=True,
                             check=True)
        return bool(out.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return True


def write_run_info(path, run, device, settings):
    """Write the commit, versions, device, seed, settings and constants of a run to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    constants = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(config).items()
                 if k.isupper() and isinstance(v, (int, float, str, tuple))}
    info = {"run": run, "commit": commit_id(), "dirty": tree_is_dirty(), "python": sys.version.split()[0], "torch": torch.__version__,
            "device": device, "base_seed": BASE_SEED, "settings": settings, "constants": constants}
    with open(path, "w") as handle:
        json.dump(info, handle, indent=2)


def migrate_log(path):
    """Rewrite an old-format training CSV header to the current columns, keeping the rows."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, newline="") as handle:
        text = handle.read()
    head, separator, rest = text.partition("\n")
    ending = "\r" if head.endswith("\r") else ""
    if head.rstrip("\r").split(",") == OLD_TRAINING_COLUMNS:
        with open(path, "w", newline="") as handle:
            handle.write(",".join(TRAINING_COLUMNS) + ending + separator + rest)


def append_log(path, row):
    """Append one row to the training CSV, writing the header first if the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    migrate_log(path)
    fresh = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRAINING_COLUMNS)
        if fresh:
            writer.writeheader()
        writer.writerow(row)


def write_done(path, run, rows, planned, reason, seconds):
    """Write the done marker with the stop reason and the last checkpoint name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    last = rows[-1]["iteration"] if rows else 0
    marker = {"run": run, "reason": reason, "iterations_done": len(rows), "iterations_planned": planned,
              "final_checkpoint": f"it_{last}.pt" if rows else None, "seconds": round(seconds, 1)}
    with open(path, "w") as handle:
        json.dump(marker, handle, indent=2)


def run_training(run="run", iterations=ITERATIONS, games=GAMES, steps=STEPS, sims=SIMS, window=WINDOW,
                 lr=LEARNING_RATE, momentum=MOMENTUM, batch_size=BATCH_SIZE, schedule=SCHEDULE, c_puct=C_PUCT,
                 seed=BASE_SEED, log_path=TRAINING_CSV, run_dir=RUNS_DIR, info_path=RUN_INFO, l2=L2_LAMBDA,
                 budget_s=None, done_path=None, liveness_patience=LIVE_PATIENCE, init_checkpoint=None, workers=1):
    """Run the training loop, using a self-play worker pool when workers is above one."""
    pool = SelfPlayPool(workers) if workers > 1 else None
    try:
        return train_loop(run, iterations, games, steps, sims, window, lr, momentum, batch_size, schedule, c_puct, seed,
                          log_path, run_dir, info_path, l2, budget_s, done_path, liveness_patience, init_checkpoint,
                          workers, pool)
    finally:
        if pool is not None:
            pool.close()


def train_loop(run, iterations, games, steps, sims, window, lr, momentum, batch_size, schedule, c_puct, seed, log_path,
               run_dir, info_path, l2, budget_s, done_path, liveness_patience, init_checkpoint, workers, pool):
    """Run the iterations of self-play, training steps, validation, checkpoint, log row and liveness check."""
    run_started = time.perf_counter()
    configure_threads()
    device = pick_device()
    torch.manual_seed(seed)
    net = OthelloNet().to(device)
    if init_checkpoint is not None:
        net.load_state_dict(torch.load(init_checkpoint, map_location=device)["state_dict"])
    optimizer = make_optimizer(net, lr, momentum, l2)
    generator = torch.Generator().manual_seed(seed)
    replay = Replay(window)
    held_out = []
    settings = {"iterations": iterations, "games": games, "steps": steps, "sims": sims, "window": window,
                "learning_rate": lr, "momentum": momentum, "batch_size": batch_size, "schedule": schedule,
                "c_puct": c_puct, "l2": l2, "seed": seed, "budget_s": budget_s, "workers": workers}
    write_run_info(info_path, run, device, settings)
    LOG.info("run %s on %s", run, device)
    rows = []
    reason = "complete"
    dead_streak = 0
    for iteration in range(1, iterations + 1):
        started = time.perf_counter()
        if budget_s is not None and rows:
            last = rows[-1]["seconds"]
            if started - run_started + last > budget_s:
                reason = "budget"
                LOG.info("stopping before iteration %d: the budget of %.0f s would be passed", iteration, budget_s)
                break
        # Self-play uses a frozen CPU copy, so training can keep updating the live weights without
        # changing the games being generated.
        play_net = copy.deepcopy(net).to("cpu").eval()
        if pool is None:
            batch = generate_games(play_net, games, seed + 1000 * iteration, sims, c_puct)
        else:
            batch = pool.generate(play_net, games, seed + 1000 * iteration, sims, c_puct)
        train_games, validation_games = split_games(batch, VALIDATION_SHARE, seed + iteration)
        replay.add(*stack_games(train_games, device))
        held_out.extend(validation_games)
        train_loss = train_steps(net, optimizer, replay, steps, batch_size, generator, lr, schedule,
                                 step_offset=(iteration - 1) * steps, total_steps=iterations * steps)
        val_loss = validation_loss(net, *stack_games(held_out, device))
        stats = liveness(net)
        save_checkpoint(run_dir / run / f"it_{iteration}.pt", net, iteration)
        row = {"run": run, "iteration": iteration, "games": games,
               "positions": sum(g["planes"].shape[0] for g in batch), "train_loss": round(train_loss, 5),
               "validation_loss": round(val_loss, 5), "seconds": round(time.perf_counter() - started, 2),
               "value_std": round(stats["value_std"], 5), "logit_std": round(stats["logit_std"], 5)}
        append_log(log_path, row)
        rows.append(row)
        LOG.info("%s", row)
        dead_streak = 0 if is_alive(stats) else dead_streak + 1
        if liveness_patience is not None and dead_streak >= liveness_patience:
            reason = "dead"
            LOG.error("network is dead after iteration %d: value std %.5f, logit std %.5f", iteration,
                      stats["value_std"], stats["logit_std"])
            break
    write_done(done_path or run_dir / run / "done.json", run, rows, iterations, reason,
               time.perf_counter() - run_started)
    if reason == "dead":
        raise DeadNetworkError(f"run {run} stopped at iteration {rows[-1]['iteration']}: the network gives nearly "
                               f"the same output for every position (value std {rows[-1]['value_std']}, "
                               f"logit std {rows[-1]['logit_std']})")
    return rows


def main():
    """Parse command-line options and start one training run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", default="run")
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--log", type=Path, default=TRAINING_CSV)
    parser.add_argument("--info", type=Path, default=RUN_INFO)
    parser.add_argument("--budget-hours", type=float, default=None)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    budget = None if args.budget_hours is None else args.budget_hours * 3600
    run_training(run=args.run, seed=args.seed, log_path=args.log, info_path=args.info, budget_s=budget,
                 workers=args.workers)


if __name__ == "__main__":
    main()

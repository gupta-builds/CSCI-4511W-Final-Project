import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import AGENT_LABELS, PROJECT_DIR, RESULTS_DIR, TRAINING_CSV

REPORT_DIR = PROJECT_DIR / "report"
FIGURE_NAMES = ["training_loss", "elo"]
INK = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"
BLUE = "#257de0"
ORANGE = "#f47230"


def read_csv(path):
    """Return the rows of a CSV file as a list of dictionaries keyed by the header."""
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def style(axis):
    """Apply the shared axis look: light spines, ticks and a grid behind the data."""
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)
    axis.tick_params(colors=INK, labelsize=8)
    axis.grid(True, color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)


def training_curves(log_csv, run, path):
    """Plot training and validation loss for one run and save it as a figure file."""
    rows = [r for r in read_csv(log_csv) if r["run"] == run]
    if not rows:
        raise ValueError(f"no rows for run {run} in {log_csv}")
    steps = [int(r["iteration"]) for r in rows]
    train = [float(r["train_loss"]) for r in rows]
    validation = [float(r["validation_loss"]) for r in rows]
    figure, axis = plt.subplots(figsize=(5.5, 3.2))
    axis.plot(steps, train, color=BLUE, linewidth=2, marker="o", markersize=4, label="Training loss")
    axis.plot(steps, validation, color=ORANGE, linewidth=2, marker="o", markersize=4, label="Validation loss")
    for values, label in ((train, "Training"), (validation, "Validation")):
        axis.annotate(label, (steps[-1], values[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                      fontsize=8, color=INK)
    axis.set_xlabel("Iteration", color=INK, fontsize=9)
    axis.set_ylabel("Loss", color=INK, fontsize=9)
    axis.set_xlim(min(steps), max(steps) + 0.18 * max(1, max(steps) - min(steps)))
    axis.legend(frameon=False, fontsize=8, labelcolor=INK)
    style(axis)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def elo_chart(elo_csv, path):
    """Draw horizontal Elo bars with bootstrap interval whiskers and save the figure."""
    rows = sorted(read_csv(elo_csv), key=lambda r: float(r["elo"]))
    labels = [AGENT_LABELS.get(r["agent"], r["agent"]) for r in rows]
    elo = [float(r["elo"]) for r in rows]
    # Error bars take distances from the point estimate, so each interval bound is converted to an offset.
    lower = [max(0.0, e - float(r["ci_low"])) for e, r in zip(elo, rows)]
    upper = [max(0.0, float(r["ci_high"]) - e) for e, r in zip(elo, rows)]
    figure, axis = plt.subplots(figsize=(5.5, 3.2))
    positions = range(len(rows))
    axis.barh(positions, elo, color=BLUE, height=0.6, xerr=[lower, upper], error_kw={"ecolor": INK, "elinewidth": 1,
                                                                                    "capsize": 3})
    for position, value, up in zip(positions, elo, upper):
        axis.annotate(f"{value:.0f}", (value + up, position), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=8, color=INK)
    axis.set_yticks(list(positions))
    axis.set_yticklabels(labels)
    axis.set_xlabel("Elo (Random = 0), 95% bootstrap interval", color=INK, fontsize=9)
    low = min(0.0, min(float(r["ci_low"]) for r in rows))
    high = max(float(r["ci_high"]) for r in rows)
    axis.set_xlim(low - 0.03 * (high - low), high + 0.12 * (high - low))
    style(axis)
    axis.grid(False, axis="y")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def make_figures(results_dir=RESULTS_DIR, training_csv=TRAINING_CSV, run="v2", report_dir=REPORT_DIR):
    """Write the loss and Elo figures, adding the first run's loss when its log exists."""
    folder = Path(report_dir) / "figures"
    training_curves(training_csv, run, folder / "training_loss.pdf")
    elo_chart(Path(results_dir) / "elo.csv", folder / "elo.pdf")
    names = list(FIGURE_NAMES)
    first_run = Path(results_dir) / "run1" / "training_log.csv"
    if first_run.exists():
        training_curves(first_run, "final", folder / "training_loss_run1.pdf")
        names.append("training_loss_run1")
    return names


def main(argv=None):
    """Parse command line paths and run, write the figures, and print each file written."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--training-log", type=Path, default=TRAINING_CSV)
    parser.add_argument("--run", default="v2")
    parser.add_argument("--report", type=Path, default=REPORT_DIR)
    args = parser.parse_args(argv)
    for name in make_figures(args.results, args.training_log, args.run, args.report):
        print(f"wrote {args.report / 'figures' / (name + '.pdf')}")


if __name__ == "__main__":
    main()

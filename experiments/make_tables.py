import argparse
import csv
import math
from pathlib import Path

from config import AGENT_LABELS, PROJECT_DIR, RESULTS_DIR, TIMING_CSV
from experiments.runners import LABELS
from experiments.stats import pairing_score, read_games, strongest_handcrafted

REPORT_DIR = PROJECT_DIR / "report"
TABLE_NAMES = ["round_robin", "ablations", "cross_inference", "elo", "timing"]
MISSING = "n/a"


def escape(text):
    """Return the text with LaTeX special characters escaped by a leading backslash."""
    for char in ("&", "%", "$", "#", "_", "{", "}"):
        text = text.replace(char, "\\" + char)
    return text


def number(value, digits=2):
    """Return a number with fixed digits, or the missing marker for None and NaN."""
    return MISSING if value is None or math.isnan(value) else f"{value:.{digits}f}"


def bound(value):
    """Return an interval bound clipped to the range 0 to 1, leaving NaN alone."""
    return value if math.isnan(value) else min(1.0, max(0.0, value))


def cell(result, games=False):
    """Return a LaTeX cell with the score, its interval and optionally the game count."""
    if result is None or result["openings"] == 0:
        return MISSING
    # A score is a share of games, so a printed interval bound outside 0 to 1 would be impossible.
    low, high = number(bound(result["low"])), number(bound(result["high"]))
    lines = [number(result["score"]), "\\scriptsize (" + low + ", " + high + ")"]
    if games:
        lines.append(f"\\scriptsize n = {2 * result['openings']}")
    return "\\shortstack{" + "\\\\".join(lines) + "}"


def tabular(columns, header, body, scale=False):
    """Build a LaTeX tabular from a header and rows, optionally scaled to the line width."""
    lines = ["\\begin{tabular}{" + columns + "}", "\\hline", " & ".join(header) + " \\\\", "\\hline"]
    lines += [" & ".join(row) + " \\\\" for row in body]
    lines += ["\\hline", "\\end{tabular}"]
    text = "\n".join(lines) + "\n"
    if scale:
        text = "\\resizebox{\\linewidth}{!}{%\n" + text + "}\n"
    return text


def round_robin_table(rows):
    """Build the round-robin table of pairing scores between every pair of agents."""
    names = list(AGENT_LABELS)
    header = ["Compared agent"] + [escape(AGENT_LABELS[name]) for name in names]
    body = []
    for a in names:
        line = [escape(AGENT_LABELS[a])]
        for b in names:
            line.append("-" if a == b else cell(pairing_score(rows, a, b)))
        body.append(line)
    return tabular("l" + "c" * len(names), header, body, scale=True)


def ablation_table(rows):
    """Build the ablation table of variant scores against the learned and handcrafted agents."""
    strongest = strongest_handcrafted(rows)
    variants = [("learned", "Learned (both heads)"), ("value_only", LABELS["value_only"]),
                ("policy_only", LABELS["policy_only"])]
    header = ["Variant", "vs " + escape(AGENT_LABELS["learned"]), "vs " + escape(AGENT_LABELS[strongest])]
    body = []
    for name, label in variants:
        versus_learned = "-" if name == "learned" else cell(pairing_score(rows, name, "learned"), games=True)
        body.append([escape(label), versus_learned, cell(pairing_score(rows, name, strongest), games=True)])
    return tabular("lcc", header, body)


def cross_inference_table(rows):
    """Build the table of scores for swapped leaf values from other networks."""
    variants = [("cross_e3", "E3 value"), ("cross_seed2", "Second-seed value head")]
    body = []
    for name, label in variants:
        result = pairing_score(rows, name, "learned")
        if result["openings"]:
            body.append([escape(label), cell(result), str(2 * result["openings"])])
    if not body:
        body.append([MISSING, MISSING, MISSING])
    return tabular("lcc", ["Swapped leaf value", "Score vs " + escape(AGENT_LABELS["learned"]), "Games"], body)


def elo_table(elo_rows):
    """Build the Elo table sorted by rating, with each agent's rating and 95 percent interval."""
    ordered = sorted(elo_rows, key=lambda r: -float(r["elo"]))
    body = [[escape(AGENT_LABELS.get(r["agent"], r["agent"])), f"{float(r['elo']):.0f}",
             f"({float(r['ci_low']):.0f}, {float(r['ci_high']):.0f})"] for r in ordered]
    return tabular("lcc", ["Agent", "Elo", "95\\% interval"], body)


def timing_table(timing_rows):
    """Build the timing table of simulations per second and move times for each device."""
    header = ["Device", "Threads", "Budget (s)", "Simulations per second", "Mean simulations per move",
              "Opening simulations per move", "Fewest simulations in a move", "Mean move time (s)"]
    body = [[escape(r["device"]), r["torch_threads"], r["budget_s"], f"{float(r['sims_per_second']):.0f}",
             f"{float(r['mean_sims_per_move']):.0f}", f"{float(r['opening_sims_per_move']):.0f}",
             r["min_sims_per_move"], f"{float(r['mean_move_time']):.4f}"] for r in timing_rows]
    return tabular("lccccccc", header, body, scale=True)


def read_csv(path):
    """Return the rows of a CSV file as a list of dictionaries keyed by the header."""
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def make_tables(results_dir=RESULTS_DIR, timing_csv=TIMING_CSV, report_dir=REPORT_DIR):
    """Write the five LaTeX tables into the report tables folder and return their names."""
    games = read_games(Path(results_dir) / "games.csv")
    tables = {"round_robin": round_robin_table(games), "ablations": ablation_table(games),
              "cross_inference": cross_inference_table(games),
              "elo": elo_table(read_csv(Path(results_dir) / "elo.csv")),
              "timing": timing_table(read_csv(timing_csv))}
    folder = Path(report_dir) / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in tables.items():
        (folder / f"{name}.tex").write_text(text)
    return sorted(tables)


def main(argv=None):
    """Parse command line paths, write the LaTeX tables, and print each file written."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--timing", type=Path, default=TIMING_CSV)
    parser.add_argument("--report", type=Path, default=REPORT_DIR)
    args = parser.parse_args(argv)
    for name in make_tables(args.results, args.timing, args.report):
        print(f"wrote {args.report / 'tables' / (name + '.tex')}")


if __name__ == "__main__":
    main()

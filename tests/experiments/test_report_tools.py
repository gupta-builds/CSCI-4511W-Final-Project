import csv

import pytest

from config import AGENT_LABELS, PROJECT_DIR
from experiments.make_tables import (MISSING, TABLE_NAMES, ablation_table, cell, cross_inference_table, elo_table,
                                     escape, make_tables, round_robin_table, timing_table)
from experiments.plots import FIGURE_NAMES, elo_chart, make_figures, training_curves
from experiments.stats import AGENTS, pairing_score, write_elo
from tests.support.helpers import LADDER, ladder_probability, synthetic_games

TIMING_FIELDS = ["device", "device_name", "torch_threads", "channels", "blocks", "batch_size", "budget_s", "moves",
                 "sims_per_second", "evals_per_second", "mean_sims_per_move", "opening_sims_per_move",
                 "min_sims_per_move", "mean_move_time", "torch_version"]


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def full_rows(extra=True, openings=8):
    rows = synthetic_games(ladder_probability, openings=openings)
    if extra:
        for opening in range(openings):
            for black, white in (("value_only", "learned"), ("learned", "value_only")):
                rows.append({"opening_id": str(opening), "black": black, "white": white, "winner": "learned"})
            for black, white in (("policy_only", "ab_mobility"), ("ab_mobility", "policy_only")):
                rows.append({"opening_id": str(opening), "black": black, "white": white, "winner": "policy_only"})
            for black, white in (("cross_e3", "learned"), ("learned", "cross_e3")):
                rows.append({"opening_id": str(opening), "black": black, "white": white, "winner": "draw"})
    return rows


def results_folder(tmp_path, rows):
    results = tmp_path / "results"
    results.mkdir()
    fields = sorted({key for row in rows for key in row})
    write_csv(results / "games.csv", fields, rows)
    write_elo(rows, results / "elo.csv", agents=AGENTS, resamples=20)
    write_csv(tmp_path / "timing.csv", TIMING_FIELDS,
              [dict.fromkeys(TIMING_FIELDS, "1") | {"device": "cpu", "budget_s": "0.1", "sims_per_second": "15578.0",
                                                    "mean_sims_per_move": "1482.2", "opening_sims_per_move": "177.4",
                                                    "min_sims_per_move": "116", "mean_move_time": "0.0951"}])
    log = tmp_path / "training_log.csv"
    write_csv(log, ["run", "iteration", "games", "positions", "train_loss", "validation_loss", "seconds"],
              [{"run": "final", "iteration": k, "games": 10, "positions": 300, "train_loss": 2.5 - 0.05 * k,
                "validation_loss": 2.6 - 0.04 * k, "seconds": 5} for k in range(1, 6)]
              + [{"run": "other", "iteration": 1, "games": 10, "positions": 300, "train_loss": 9, "validation_loss": 9,
                  "seconds": 5}])
    return results, tmp_path / "timing.csv", log


def test_escape_protects_latex_characters():
    assert escape("a_b & 50% #1 {x}") == "a\\_b \\& 50\\% \\#1 \\{x\\}"


def test_a_cell_shows_the_score_the_interval_and_optionally_the_game_count():
    result = {"score": 0.75, "low": 0.6, "high": 0.9, "openings": 50}
    assert cell(result) == "\\shortstack{0.75\\\\\\scriptsize (0.60, 0.90)}"
    assert "n = 100" in cell(result, games=True)
    assert cell({"score": float("nan"), "low": 0, "high": 0, "openings": 0}) == MISSING


def test_a_cell_clips_interval_bounds_to_the_range_zero_to_one_and_keeps_the_score():
    below = {"score": 0.004, "low": -0.0031, "high": 0.0112, "openings": 100}
    assert cell(below) == "\\shortstack{0.00\\\\\\scriptsize (0.00, 0.01)}"
    above = {"score": 0.996, "low": 0.9888, "high": 1.0031, "openings": 100}
    assert cell(above) == "\\shortstack{1.00\\\\\\scriptsize (0.99, 1.00)}"
    inside = {"score": 0.5, "low": 0.4, "high": 0.6, "openings": 100}
    assert cell(inside) == "\\shortstack{0.50\\\\\\scriptsize (0.40, 0.60)}"
    assert "-0.0" not in cell(below, games=True)


def test_round_robin_table_has_a_row_per_agent_and_a_cell_per_opponent():
    rows = full_rows(extra=False)
    text = round_robin_table(rows)
    body = [line for line in text.splitlines() if line.endswith("\\\\") and line.startswith(tuple(
        AGENT_LABELS.values()))]
    assert len(body) == 7
    assert all(line.count("&") == 7 for line in body)
    learned = next(line for line in body if line.startswith(AGENT_LABELS["learned"]))
    expected = pairing_score(rows, "learned", "random")
    assert f"{expected['score']:.2f}" in learned
    assert learned.split(" & ")[7] == "- \\\\"
    assert text.count("\\begin{tabular}") == text.count("\\end{tabular}") == 1


def test_ablation_and_cross_tables_read_the_matching_pairings_only():
    rows = full_rows()
    ablation = ablation_table(rows)
    assert "Value head only" in ablation and "Policy head only" in ablation
    assert "vs " + AGENT_LABELS["ab_mobility"] in ablation
    cross = cross_inference_table(rows)
    assert "E3 value" in cross and "Second-seed" not in cross
    assert "n = 16" in ablation


def test_tables_without_ablation_rows_show_not_available_instead_of_failing():
    rows = full_rows(extra=False)
    assert MISSING in ablation_table(rows)
    assert MISSING in cross_inference_table(rows)


def test_elo_table_is_sorted_from_strongest_to_weakest():
    rows = [{"agent": "random", "elo": "0", "ci_low": "0", "ci_high": "0"},
            {"agent": "learned", "elo": "812.4", "ci_low": "780", "ci_high": "850"},
            {"agent": "greedy", "elo": "100", "ci_low": "70", "ci_high": "130"}]
    body = [line for line in elo_table(rows).splitlines() if line.endswith("\\\\")][1:]
    assert [line.split(" & ")[0] for line in body] == [AGENT_LABELS["learned"], AGENT_LABELS["greedy"],
                                                      AGENT_LABELS["random"]]
    assert "812" in body[0] and "(780, 850)" in body[0]


def test_timing_table_lists_the_measured_rows():
    row = dict.fromkeys(TIMING_FIELDS, "1") | {"device": "cpu", "budget_s": "0.1", "sims_per_second": "15578.0",
                                               "mean_sims_per_move": "1482.2", "opening_sims_per_move": "177.4",
                                               "min_sims_per_move": "116", "mean_move_time": "0.0951"}
    text = timing_table([row])
    assert "15578" in text and "0.0951" in text and "cpu" in text


def test_make_tables_writes_every_table_file_from_the_csv_files(tmp_path):
    results, timing, _ = results_folder(tmp_path, full_rows())
    report = tmp_path / "report"
    assert make_tables(results, timing, report) == sorted(TABLE_NAMES)
    for name in TABLE_NAMES:
        text = (report / "tables" / f"{name}.tex").read_text()
        assert "\\begin{tabular}" in text and "\u2014" not in text


def test_figures_are_written_as_pdf_files(tmp_path):
    results, _, log = results_folder(tmp_path, full_rows())
    report = tmp_path / "report"
    assert make_figures(results, log, "final", report) == FIGURE_NAMES
    for name in FIGURE_NAMES:
        data = (report / "figures" / f"{name}.pdf").read_bytes()
        assert data.startswith(b"%PDF") and len(data) > 1000


def test_the_first_runs_training_curve_is_drawn_only_when_its_log_exists(tmp_path):
    results, _, log = results_folder(tmp_path, full_rows())
    report = tmp_path / "report"
    (results / "run1").mkdir()
    (results / "run1" / "training_log.csv").write_text(log.read_text())
    names = make_figures(results, log, "final", report)
    assert names == FIGURE_NAMES + ["training_loss_run1"]
    assert (report / "figures" / "training_loss_run1.pdf").read_bytes().startswith(b"%PDF")


def test_training_curves_reject_a_run_with_no_rows(tmp_path):
    _, _, log = results_folder(tmp_path, full_rows(openings=2))
    with pytest.raises(ValueError):
        training_curves(log, "missing", tmp_path / "x.pdf")


def test_elo_chart_handles_a_degenerate_interval(tmp_path):
    path = tmp_path / "elo.csv"
    write_csv(path, ["agent", "elo", "ci_low", "ci_high"],
              [{"agent": name, "elo": 100 * i, "ci_low": 100 * i, "ci_high": 100 * i} for i, name in
               enumerate(LADDER)])
    elo_chart(path, tmp_path / "chart.pdf")
    data = (tmp_path / "chart.pdf").read_bytes()
    assert data.startswith(b"%PDF") and data.rstrip().endswith(b"%%EOF")


SKELETON = PROJECT_DIR / "report"
HEADINGS = ["Abstract", "Introduction", "Background and Related Work", "Problem Statement", "Methods",
            "Experiment and Results", "Conclusion"]


def test_the_skeleton_has_the_eight_headings_in_order_and_the_author_name():
    import re
    text = (SKELETON / "main.tex").read_text(encoding="utf-8")
    body = text.split("\\begin{document}")[1]
    assert re.findall(r"\\section\*?\{([^}]+)\}", body) == HEADINGS
    assert re.findall(r"\\renewcommand\{\\refname\}\{\d\.\\quad ([^}]+)\}", body) == ["References"]
    assert text.index("\\section{Conclusion}") < text.index("\\renewcommand{\\refname}{7.\\quad References}")
    assert "\\bibliographystyle{plainurl}" in text and "\\bibliography{citations}" in text
    assert "\\author{Anant Gupta}" in text and "\\usepackage{xurl}" in text
    assert text.count("\\footnote{") >= 1
    assert "\u2014" not in text and "[?]" not in text


def test_every_input_and_figure_in_the_skeleton_exists_once_the_files_are_generated(tmp_path):
    import re
    results, timing, log = results_folder(tmp_path, full_rows())
    report = tmp_path / "report"
    make_tables(results, timing, report)
    make_figures(results, log, "final", report)
    text = (SKELETON / "main.tex").read_text(encoding="utf-8")
    inputs = re.findall(r"\\input\{([^}]+)\}", text)
    figures = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text)
    assert set(inputs) <= {f"tables/{name}.tex" for name in TABLE_NAMES}
    assert set(figures) <= {f"figures/{name}.pdf" for name in FIGURE_NAMES}
    for path in inputs + figures:
        assert (report / path).exists(), path


def test_every_cite_key_exists_in_the_bibliography_and_the_entries_are_unchanged_in_form():
    import re
    text = (SKELETON / "main.tex").read_text(encoding="utf-8")
    bib = (SKELETON / "citations.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"^@\w+\{([^,]+),", bib, flags=re.M | re.I))
    cited = {k.strip() for group in re.findall(r"\\cite[^{]*\{([^}]+)\}", text) for k in group.split(",")}
    assert cited <= keys
    assert "russell2020aima" in keys

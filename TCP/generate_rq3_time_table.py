#!/usr/bin/env python3
"""
Generate RQ3.2 prioritization-time table – submodTSO (UniXcoder + Cosine)
vs all FAST variants.

RQ3.2: How long does SubmodTSO take to prioritize a test suite compared with
state-of-the-art test case prioritization methods?

Columns:
  submodTSO:  Facility Loc., Log Det., Graph Cut  (single-run time, unixcoder+cosine)
  FAST:       pw, all, sqrt, log, one             (median time across 50 runs)

Rows: 6 Defects4J projects + Min / Median / Mean / Max summary.
"""

import pathlib
import csv
import statistics

ROOT = pathlib.Path(__file__).resolve().parent
OUT_PATH = ROOT / "plots" / "rq3_2_time_table.txt"

PROJECTS = ["Chart", "Closure", "Lang", "Math", "Mockito", "Time"]

# ── submodTSO: unixcoder + cosine ───────────────────────────────────────
SUBMOD_ALGOS = ["FALCON", "LOGDET", "GRAPHCUT"]
SUBMOD_LABELS = {
    "FALCON":   "FL",
    "LOGDET":   "Log-Det",
    "GRAPHCUT": "GC",
}

# ── FAST variants ────────────────────────────────────────────────────────
FAST_VARIANTS = ["FAST-pw", "FAST-all", "FAST-sqrt", "FAST-log", "FAST-one"]
FAST_LABELS = {
    "FAST-pw":   "pw",
    "FAST-all":  "all",
    "FAST-sqrt": "sqrt",
    "FAST-log":  "log",
    "FAST-one":  "one",
}


def load_submod_prioritization_time(project, algo):
    """Read PrioritizationTime from the submodTSO TSV (single run)."""
    tsv = (ROOT / "output" / project / algo
           / f"{algo}-unixcoder-cosine-bbox.tsv")
    if not tsv.exists():
        return float("nan")
    with open(tsv) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            return float(row["PrioritizationTime"])
    return float("nan")


def load_fast_median_prioritization_time(project, variant):
    """Read per-run PrioritizationTime from the FAST TSV, return the median."""
    tsv = ROOT / "output" / project / "FAST" / f"{variant}-bbox.tsv"
    if not tsv.exists():
        return float("nan")
    times = []
    with open(tsv) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            times.append(float(row["PrioritizationTime"]))
    return statistics.median(times) if times else float("nan")


def generate_rq3_time_table():
    # ── load submodTSO prioritization times ───────────────────────────────
    submod_data = {}  # (project, algo) -> time
    for proj in PROJECTS:
        for algo in SUBMOD_ALGOS:
            submod_data[(proj, algo)] = load_submod_prioritization_time(
                proj, algo)

    # ── load FAST median prioritization times ─────────────────────────────
    fast_data = {}  # (project, variant) -> median time
    for proj in PROJECTS:
        for variant in FAST_VARIANTS:
            fast_data[(proj, variant)] = (
                load_fast_median_prioritization_time(proj, variant))

    # ── column values by project ──────────────────────────────────────────
    submod_cols = {
        algo: [submod_data.get((p, algo), float("nan")) for p in PROJECTS]
        for algo in SUBMOD_ALGOS
    }
    fast_cols = {
        v: [fast_data.get((p, v), float("nan")) for p in PROJECTS]
        for v in FAST_VARIANTS
    }

    # ── summary stats ─────────────────────────────────────────────────────
    def summary(vals):
        return {
            "Min":    min(vals),
            "Median": statistics.median(vals),
            "Mean":   statistics.mean(vals),
            "Max":    max(vals),
        }

    submod_summary = {algo: summary(submod_cols[algo])
                      for algo in SUBMOD_ALGOS}
    fast_summary = {v: summary(fast_cols[v]) for v in FAST_VARIANTS}

    SUMMARY_LABELS = ["Min", "Median", "Mean", "Max"]

    # ── format table ──────────────────────────────────────────────────────
    COL_W = 10
    PROJ_W = 10

    def fmt(v):
        return f"{v:.4f}"

    # Header line 1: group names
    header_group = f"{'':>{PROJ_W}}"
    header_col = f"{'Project':>{PROJ_W}}"
    sep_parts = ["-" * PROJ_W]

    # submodTSO columns
    for algo in SUBMOD_ALGOS:
        label = SUBMOD_LABELS[algo]
        span = COL_W
        header_group += " | " + label.center(span)
        header_col += " | " + "".center(span)
        sep_parts.append("-" * span)

    # FAST columns
    fast_span = COL_W * len(FAST_VARIANTS) + (len(FAST_VARIANTS) - 1) * 3
    header_group += " | " + "FAST".center(fast_span)
    for v in FAST_VARIANTS:
        header_col += " | " + FAST_LABELS[v].center(COL_W)
        sep_parts.append("-" * COL_W)

    separator = "-+-".join(sep_parts)

    lines = []
    lines.append("")
    lines.append("RQ3.2: submodTSO (UniXcoder, Cosine) vs FAST variants "
                 "— Median Prioritization Time (s)")
    lines.append("=" * len(separator))
    lines.append("")
    lines.append(header_group)
    lines.append(header_col)
    lines.append(separator)

    # Data rows
    for i, proj in enumerate(PROJECTS):
        row = f"{proj:>{PROJ_W}}"
        for algo in SUBMOD_ALGOS:
            row += " | " + fmt(submod_cols[algo][i]).center(COL_W)
        for v in FAST_VARIANTS:
            row += " | " + fmt(fast_cols[v][i]).center(COL_W)
        lines.append(row)

    lines.append(separator)

    # Summary rows
    for sl in SUMMARY_LABELS:
        row = f"{sl:>{PROJ_W}}"
        for algo in SUBMOD_ALGOS:
            row += " | " + fmt(submod_summary[algo][sl]).center(COL_W)
        for v in FAST_VARIANTS:
            row += " | " + fmt(fast_summary[v][sl]).center(COL_W)
        lines.append(row)

    lines.append(separator)
    lines.append("")

    table_text = "\n".join(lines)

    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w") as f:
        f.write(table_text)

    print(table_text)
    print(f"\nSaved to {OUT_PATH}")
    return table_text


if __name__ == "__main__":
    generate_rq3_time_table()

#!/usr/bin/env python3
"""
Generate RQ3.1 table – submodTSO (UniXcoder + Cosine) vs all FAST variants.

RQ3.1: How fast does a test suite prioritized using SubmodTSO detect faults
compared to state-of-the-art test case prioritization methods?

Columns:
  submodTSO:  Facility Loc., Log Det., Graph Cut  (single-run APFD, unixcoder+cosine)
  FAST:       pw, all, sqrt, log, one             (median APFD across 50 runs)

Rows: 6 Defects4J projects + Min / Median / Mean / Max summary.
"""

import pathlib
import csv
import statistics

ROOT = pathlib.Path(__file__).resolve().parent
CSV_PATH = ROOT / "output" / "comprehensive_results_all_projects.csv"
OUT_PATH = ROOT / "plots" / "rq3_1_table.txt"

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


def load_fast_median_apfd(project, variant):
    """Read per-run APFD from the bbox TSV and return the median."""
    tsv = ROOT / "output" / project / "FAST" / f"{variant}-bbox.tsv"
    if not tsv.exists():
        return float("nan")
    apfds = []
    with open(tsv) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            apfds.append(float(row["APFD"]))
    return statistics.median(apfds) if apfds else float("nan")


def generate_rq3_table():
    # ── load CSV for submodTSO values ────────────────────────────────────
    rows = []
    with open(CSV_PATH) as f:
        for r in csv.DictReader(f):
            rows.append(r)

    submod_data = {}  # (project, algo) -> apfd
    for r in rows:
        if r["Type"] != "Submodular-Emb":
            continue
        method = r["Method"]
        algo, model = method.split("-", 1)
        if model != "unixcoder" or r["Metric"] != "cosine":
            continue
        apfd = float(r["APFD"].split("±")[0].strip())
        submod_data[(r["Project"], algo)] = apfd

    # ── load FAST median APFD from raw TSVs ──────────────────────────────
    fast_data = {}  # (project, variant) -> median apfd
    for proj in PROJECTS:
        for variant in FAST_VARIANTS:
            fast_data[(proj, variant)] = load_fast_median_apfd(proj, variant)

    # ── column values by project ─────────────────────────────────────────
    submod_cols = {algo: [submod_data.get((p, algo), float("nan")) for p in PROJECTS]
                   for algo in SUBMOD_ALGOS}
    fast_cols = {v: [fast_data.get((p, v), float("nan")) for p in PROJECTS]
                 for v in FAST_VARIANTS}

    # ── summary stats ────────────────────────────────────────────────────
    def summary(vals):
        return {
            "Min":    min(vals),
            "Median": statistics.median(vals),
            "Mean":   statistics.mean(vals),
            "Max":    max(vals),
        }

    submod_summary = {algo: summary(submod_cols[algo]) for algo in SUBMOD_ALGOS}
    fast_summary = {v: summary(fast_cols[v]) for v in FAST_VARIANTS}

    SUMMARY_LABELS = ["Min", "Median", "Mean", "Max"]

    # ── format table ─────────────────────────────────────────────────────
    COL_W = 8
    PROJ_W = 10

    def fmt(v):
        return f"{v:.4f}"

    # Header line 1: group names
    header_group = f"{'':>{PROJ_W}}"
    header_col = f"{'Project':>{PROJ_W}}"
    sep_parts = ["-" * PROJ_W]

    # submodTSO columns (one value each)
    for algo in SUBMOD_ALGOS:
        label = SUBMOD_LABELS[algo]
        span = COL_W
        header_group += " | " + label.center(span)
        header_col += " | " + "".center(span)
        sep_parts.append("-" * span)

    # FAST columns
    fast_span = COL_W * len(FAST_VARIANTS) + (len(FAST_VARIANTS) - 1)
    header_group += " | " + "FAST".center(fast_span)
    for v in FAST_VARIANTS:
        header_col += " | " + FAST_LABELS[v].center(COL_W)
        sep_parts.append("-" * COL_W)

    separator = "-+-".join(sep_parts)

    lines = []
    lines.append("")
    lines.append("RQ3.1: submodTSO (UniXcoder, Cosine) vs FAST variants — Median APFD")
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
    generate_rq3_table()

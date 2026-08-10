#!/usr/bin/env python3
"""
Generate submodular objectives comparison table (txt) – UniXcoder embedding
across 3 submodular methods × 2 similarity measures × 6 projects.

This table compares the three submodular objectives (Facility Location,
Log-Determinant, Graph-Cut) using UniXcoder embeddings with both cosine
and Euclidean similarity metrics.
"""

import pathlib
import csv
import statistics

ROOT = pathlib.Path(__file__).resolve().parent
CSV_PATH = ROOT / "output" / "comprehensive_results_all_projects.csv"
OUT_PATH = ROOT / "plots" / "submodular_objectives_table.txt"

PROJECTS   = ["Chart", "Closure", "Lang", "Math", "Mockito", "Time"]
ALGORITHMS = ["FALCON", "LOGDET", "GRAPHCUT"]
METRICS    = ["cosine", "euclidean"]

ALGO_LABELS = {
    "FALCON":   "FL",
    "LOGDET":   "Log-Det",
    "GRAPHCUT": "GC",
}


def generate_rq1_table():
    # ── load data ───────────────────────────────────────────────────────
    rows = []
    with open(CSV_PATH) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    # Filter: UniXcoder, Submodular-Emb only
    data = {}  # (project, algorithm, metric) -> apfd
    for r in rows:
        if r["Type"] != "Submodular-Emb":
            continue
        method = r["Method"]
        algo, model = method.split("-", 1)
        if model != "unixcoder":
            continue
        apfd = float(r["APFD"].split("±")[0].strip())
        data[(r["Project"], algo, r["Metric"])] = apfd

    # ── build column values ─────────────────────────────────────────────
    # columns[algo][metric] = list of APFD values in project order
    columns = {}
    for algo in ALGORITHMS:
        columns[algo] = {}
        for met in METRICS:
            columns[algo][met] = [data.get((p, algo, met), float("nan"))
                                  for p in PROJECTS]

    # ── summary stats ───────────────────────────────────────────────────
    def summary_rows(vals):
        return {
            "Min":    min(vals),
            "Median": statistics.median(vals),
            "Mean":   statistics.mean(vals),
            "Max":    max(vals),
        }

    summaries = {}
    for algo in ALGORITHMS:
        summaries[algo] = {}
        for met in METRICS:
            summaries[algo][met] = summary_rows(columns[algo][met])

    SUMMARY_LABELS = ["Min", "Median", "Mean", "Max"]

    # ── format table ──────────────────────────────────────────────────────
    COL_W = 8   # width for each numeric column
    PROJ_W = 10  # width for project name column

    def fmt(v):
        return f"{v:.4f}"

    # Build header
    header_algo = f"{'':>{PROJ_W}}"
    header_met  = f"{'Project':>{PROJ_W}}"
    sep_parts   = ["-" * PROJ_W]

    for algo in ALGORITHMS:
        label = ALGO_LABELS[algo]
        span = COL_W * 2 + 3  # two columns + separator space
        header_algo += " | " + label.center(span)
        header_met  += " | " + "Cosine".center(COL_W) + " " + "Euclid.".center(COL_W)
        sep_parts.append("-" * span)

    separator = "-+-".join(sep_parts)

    lines = []
    lines.append("")
    lines.append("APFD by Submodular Objective × Similarity Measure (UniXcoder)")
    lines.append("=" * len(separator))
    lines.append("")
    lines.append(header_algo)
    lines.append(header_met)
    lines.append(separator)

    # Data rows
    for proj in PROJECTS:
        row = f"{proj:>{PROJ_W}}"
        for algo in ALGORITHMS:
            vc = data.get((proj, algo, "cosine"), float("nan"))
            ve = data.get((proj, algo, "euclidean"), float("nan"))
            row += " | " + fmt(vc).center(COL_W) + " " + fmt(ve).center(COL_W)
        lines.append(row)

    lines.append(separator)

    # Summary rows
    for sl in SUMMARY_LABELS:
        row = f"{sl:>{PROJ_W}}"
        for algo in ALGORITHMS:
            vc = summaries[algo]["cosine"][sl]
            ve = summaries[algo]["euclidean"][sl]
            row += " | " + fmt(vc).center(COL_W) + " " + fmt(ve).center(COL_W)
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
    generate_rq1_table()

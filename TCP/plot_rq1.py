#!/usr/bin/env python3
"""
RQ1 – Which code-embedding model and similarity measure yield the most
effective test representation for submodTSO?

Produces a 3-panel grouped bar chart (FALCON | LOGDET | GRAPHCUT).
Each panel: 4 embedding models × 2 similarity measures (cosine vs euclidean).
Y-axis: median APFD across the 6 Defects4J projects; error bars = std-dev.
"""

import pathlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# ── paths ───────────────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parent
CSV  = ROOT / "output" / "comprehensive_results_all_projects.csv"
OUT  = ROOT / "plots"
OUT.mkdir(exist_ok=True)

# ── load & clean ────────────────────────────────────────────────────────
df = pd.read_csv(CSV)

# Parse APFD: "0.7263 ± 0.0000" → float
df["apfd"] = df["APFD"].str.split("±").str[0].astype(float)

# Keep only submodular-embedding rows
df = df[df["Type"] == "Submodular-Emb"].copy()

# Extract algorithm and model from Method column (e.g. "FALCON-unixcoder")
df["algorithm"] = df["Method"].str.split("-", n=1).str[0]
df["model"]     = df["Method"].str.split("-", n=1).str[1]

# ── config ──────────────────────────────────────────────────────────────
ALGORITHMS = ["FALCON", "LOGDET", "GRAPHCUT"]
MODELS     = ["codebert", "graphcodebert", "starencoder", "unixcoder"]
METRICS    = ["cosine", "euclidean"]
MODEL_LABELS = {
    "codebert":      "CodeBERT",
    "graphcodebert": "GraphCodeBERT",
    "starencoder":   "StarEncoder",
    "unixcoder":     "UniXcoder",
}
ALGO_TITLES = {
    "FALCON":   "Facility Location",
    "LOGDET":   "Log-Determinant",
    "GRAPHCUT": "Graph-Cut",
}
COLORS = {"cosine": "#4878CF", "euclidean": "#D65F5F"}  # blue / red

# ── aggregate: median ± std across projects ─────────────────────────────
records = []
for algo in ALGORITHMS:
    for model in MODELS:
        for metric in METRICS:
            mask = (
                (df["algorithm"] == algo)
                & (df["model"] == model)
                & (df["Metric"] == metric)
            )
            vals = df.loc[mask, "apfd"].values
            records.append({
                "algorithm": algo,
                "model": model,
                "metric": metric,
                "median": np.median(vals),
                "std":    np.std(vals),
                "n":      len(vals),
            })

agg = pd.DataFrame(records)

# ── plot ────────────────────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)

x = np.arange(len(MODELS))
bar_width = 0.32

for ax, algo in zip(axes, ALGORITHMS):
    for i, metric in enumerate(METRICS):
        subset = agg[(agg["algorithm"] == algo) & (agg["metric"] == metric)]
        # Ensure order matches MODELS
        subset = subset.set_index("model").loc[MODELS]

        offset = (i - 0.5) * bar_width
        bars = ax.bar(
            x + offset,
            subset["median"],
            bar_width,
            yerr=subset["std"],
            label=metric.capitalize(),
            color=COLORS[metric],
            edgecolor="white",
            linewidth=0.5,
            capsize=3,
            error_kw={"linewidth": 1.0},
        )

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], rotation=20, ha="right")
    ax.set_title(ALGO_TITLES[algo], fontweight="bold")
    ax.set_ylim(0.40, 0.85)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.05))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

axes[0].set_ylabel("APFD (median)")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=2,
               frameon=False)

# fig.suptitle(
#     "RQ1: Embedding Model × Similarity Measure",
#     fontsize=14, fontweight="bold", y=1.02,
# )
fig.tight_layout()

# ── save ────────────────────────────────────────────────────────────────
fig.savefig(OUT / "rq1_embedding_comparison.pdf", bbox_inches="tight")
fig.savefig(OUT / "rq1_embedding_comparison.png", bbox_inches="tight", dpi=300)
print(f"Saved to {OUT / 'rq1_embedding_comparison.pdf'}")
print(f"Saved to {OUT / 'rq1_embedding_comparison.png'}")

# ── print summary table ────────────────────────────────────────────────
print("\n── Summary (median ± std across 6 projects) ──")
for algo in ALGORITHMS:
    print(f"\n{algo}:")
    sub = agg[agg["algorithm"] == algo].copy()
    for _, row in sub.iterrows():
        print(f"  {row['model']:16s}  {row['metric']:10s}  "
              f"{row['median']:.4f} ± {row['std']:.4f}")

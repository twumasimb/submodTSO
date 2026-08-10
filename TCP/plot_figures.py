#!/usr/bin/env python3
"""
Regenerates the "PLOTTING RESULT" figures from z_notebook.ipynb, but
reads every number from output/comprehensive_results_all_projects.csv instead
of the literals that were copy-pasted into the notebook cells.

Research Questions (per paper):
  RQ1    – Representation: embedding model × similarity metric comparison
  RQ3.1  – TCP Effectiveness: FAST-log vs. SubmodTSO, per project

Additional analyses:
  - Runtime vs. effectiveness trade-off, all methods
  - FALCON (cosine) effectiveness heatmap: embedding model x project
  - Cosine vs. Euclidean median APFD per embedding model

"Best" / "overall" values are derived from the data (median across the six
Defects4J projects), not hardcoded, so the figures update automatically when
output/comprehensive_results_all_projects.csv changes (e.g. new embedding
models or projects are added).
"""

import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ── paths ───────────────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parent
CSV = ROOT / "output" / "comprehensive_results_all_projects.csv"
OUT = ROOT / "plots"
OUT.mkdir(exist_ok=True)

PROJECTS = ["Chart", "Closure", "Lang", "Math", "Mockito", "Time"]

MODEL_LABELS = {
    "codebert": "CodeBERT",
    "graphcodebert": "GraphCodeBERT",
    "starencoder": "StarEncoder",
    "unixcoder": "UniXcoder",
}

FAMILY_COLORS = {
    "FAST": "#3498db",
    "FALCON": "#2ecc71",
    "LOGDET": "#e67e22",
    "GRAPHCUT": "#e74c3c",
}
FAMILY_MARKERS = {"FAST": "o", "FALCON": "s", "LOGDET": "^", "GRAPHCUT": "D"}

RQ1_ALGORITHMS = ["FALCON", "LOGDET", "GRAPHCUT"]
RQ1_MODELS = ["codebert", "graphcodebert", "starencoder", "unixcoder"]
RQ1_METRICS = ["cosine", "euclidean"]
RQ1_ALGO_TITLES = {
    "FALCON": "Facility Location",
    "LOGDET": "Log-Determinant",
    "GRAPHCUT": "Graph-Cut",
}
RQ1_METRIC_COLORS = {"cosine": "#4878CF", "euclidean": "#D65F5F"}


# ── load & clean ────────────────────────────────────────────────────────
def load_data():
    df = pd.read_csv(CSV)
    df["apfd"] = df["APFD"].str.split("±").str[0].astype(float)
    df["prior_s"] = df["Prior (s)"].astype(float)

    is_submod = df["Type"] == "Submodular-Emb"
    df.loc[is_submod, "algorithm"] = df.loc[is_submod, "Method"].str.split("-", n=1).str[0]
    df.loc[is_submod, "model"] = df.loc[is_submod, "Method"].str.split("-", n=1).str[1]
    return df


def model_label(model):
    return MODEL_LABELS.get(model, model)


# ── RQ3.1: FAST-log vs. best FALCON variant, per project ──────────────────
def plot_rq3_1_effectiveness(df):
    falcon = df[df["algorithm"] == "FALCON"]

    # Pick the (model, metric) combo with the highest median APFD across projects.
    medians = falcon.groupby(["model", "Metric"])["apfd"].median()
    best_model, best_metric = medians.idxmax()
    best_label = f"FALCON-{model_label(best_model)}-{best_metric}"

    fast_log = (df[df["Method"] == "FAST-log"]
                .set_index("Project").loc[PROJECTS, "apfd"])
    falcon_best = (falcon[(falcon["model"] == best_model) & (falcon["Metric"] == best_metric)]
                   .set_index("Project").loc[PROJECTS, "apfd"])

    x = np.arange(len(PROJECTS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, fast_log.values, width, label="FAST-log", color="#E74C3C")
    ax.bar(x + width / 2, falcon_best.values, width, label=best_label, color="#3498DB")

    ax.set_xlabel("Projects", fontsize=12)
    ax.set_ylabel("APFD", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(PROJECTS)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False, fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    for i, (f, falc) in enumerate(zip(fast_log.values, falcon_best.values)):
        improvement = (falc - f) / f * 100
        ax.text(i + width / 2, falc + 0.01, f"+{improvement:.1f}%",
                 ha="center", va="bottom", fontsize=9, color="#2980B9", fontweight="bold")

    plt.tight_layout()
    fig.savefig(OUT / "rq3_1_per_project_comparison.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT / 'rq3_1_per_project_comparison.pdf'}  (best FALCON variant: {best_label})")


# ── RQ1: embedding model x similarity measure comparison, per algorithm ───
def plot_rq1_embedding_comparison(df):
    submod = df[df["Type"] == "Submodular-Emb"]

    records = []
    for algo in RQ1_ALGORITHMS:
        for model in RQ1_MODELS:
            for metric in RQ1_METRICS:
                mask = (
                    (submod["algorithm"] == algo)
                    & (submod["model"] == model)
                    & (submod["Metric"] == metric)
                )
                vals = submod.loc[mask, "apfd"].values
                records.append({
                    "algorithm": algo,
                    "model": model,
                    "metric": metric,
                    "median": np.median(vals),
                    "std": np.std(vals),
                    "n": len(vals),
                })
    agg = pd.DataFrame(records)

    with mpl.rc_context({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
    }):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)

        x = np.arange(len(RQ1_MODELS))
        bar_width = 0.32

        for ax, algo in zip(axes, RQ1_ALGORITHMS):
            for i, metric in enumerate(RQ1_METRICS):
                subset = agg[(agg["algorithm"] == algo) & (agg["metric"] == metric)]
                subset = subset.set_index("model").loc[RQ1_MODELS]

                offset = (i - 0.5) * bar_width
                ax.bar(
                    x + offset,
                    subset["median"],
                    bar_width,
                    yerr=subset["std"],
                    label=metric.capitalize(),
                    color=RQ1_METRIC_COLORS[metric],
                    edgecolor="white",
                    linewidth=0.5,
                    capsize=3,
                    error_kw={"linewidth": 1.0},
                )

            ax.set_xticks(x)
            ax.set_xticklabels([model_label(m) for m in RQ1_MODELS], rotation=20, ha="right")
            ax.set_title(RQ1_ALGO_TITLES[algo], fontweight="bold")
            ax.set_ylim(0.40, 0.85)
            ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.05))
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.set_axisbelow(True)

        axes[0].set_ylabel("APFD (median)")
        axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=2, frameon=False)

        fig.tight_layout()
        fig.savefig(OUT / "rq1_embedding_comparison.pdf", bbox_inches="tight")
        fig.savefig(OUT / "rq1_embedding_comparison.png", bbox_inches="tight", dpi=300)
        plt.close(fig)
    print(f"Saved {OUT / 'rq1_embedding_comparison.pdf'}")
    print(f"Saved {OUT / 'rq1_embedding_comparison.png'}")


# ── RQ2: runtime vs. effectiveness trade-off, all methods ────────────────
def build_rq2_table(df):
    records = []

    fast = df[df["Type"] == "FAST-Shingles"]
    for method, g in fast.groupby("Method"):
        records.append(("FAST", method, g["prior_s"].median(), g["apfd"].median()))

    submod = df[df["Type"] == "Submodular-Emb"]
    for (algo, model, metric), g in submod.groupby(["algorithm", "model", "Metric"]):
        label = f"{algo}-{model_label(model)}-{metric}"
        records.append((algo, label, g["prior_s"].median(), g["apfd"].median()))

    return pd.DataFrame(records, columns=["family", "method", "runtime", "apfd"])


def plot_rq2(rq2_df):
    fig, ax = plt.subplots(figsize=(12, 7))

    for family in ["FAST", "FALCON", "LOGDET", "GRAPHCUT"]:
        sub = rq2_df[rq2_df["family"] == family]
        if sub.empty:
            continue
        ax.scatter(sub["runtime"], sub["apfd"], s=120, alpha=0.7,
                    color=FAMILY_COLORS[family], marker=FAMILY_MARKERS[family],
                    label=family, edgecolors="black", linewidth=1.2)

    ax.set_xscale("log")
    ax.set_xlabel("Median Prioritization Time (log scale, seconds)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Median APFD", fontsize=13, fontweight="bold")
    ax.legend(loc="upper center", frameon=True, fontsize=11, framealpha=0.9,
              edgecolor="gray", ncol=4, bbox_to_anchor=(0.5, 1.02))
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)

    # Annotate the best (highest median APFD) method within each family, and
    # single out whichever of those is the best overall.
    overall_best = rq2_df.loc[rq2_df["apfd"].idxmax()]
    for family in ["FAST", "FALCON", "LOGDET", "GRAPHCUT"]:
        sub = rq2_df[rq2_df["family"] == family]
        if sub.empty:
            continue
        best = sub.loc[sub["apfd"].idxmax()]
        tag = "Best Overall" if best["method"] == overall_best["method"] else f"Best {family}"
        ax.annotate(
            f"{tag}\n({best['runtime']:.2f}s, {best['apfd']:.3f})",
            xy=(best["runtime"], best["apfd"]),
            xytext=(15, 10), textcoords="offset points", fontsize=9, ha="left",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.8),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.3", color="gray", lw=1),
        )

    y_pad = 0.03
    ax.set_ylim(rq2_df["apfd"].min() - y_pad, rq2_df["apfd"].max() + y_pad)
    ax.set_xlim(rq2_df["runtime"].min() / 2, rq2_df["runtime"].max() * 2)

    # Background bands relative to the observed APFD range.
    ax.axhspan(0.70, ax.get_ylim()[1], alpha=0.1, color="green")
    ax.axhspan(ax.get_ylim()[0], 0.60, alpha=0.1, color="red")

    plt.tight_layout()
    fig.savefig(OUT / "rq2_runtime_vs_apfd.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT / 'rq2_runtime_vs_apfd.pdf'}")


# ── RQ1: FALCON-cosine heatmap (embedding model x project) ────────────────
def plot_rq1_heatmap(df):
    falcon_cos = df[(df["algorithm"] == "FALCON") & (df["Metric"] == "cosine")]
    pivot = falcon_cos.pivot(index="model", columns="Project", values="apfd")
    pivot = pivot[PROJECTS]
    pivot["Overall"] = pivot.median(axis=1)
    pivot.index = [model_label(m) for m in pivot.index]
    pivot = pivot.sort_index()

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn", center=pivot.values.mean(),
                linewidths=0.5, cbar_kws={"label": "APFD"}, ax=ax)
    ax.set_xlabel("Projects", fontsize=12)
    ax.set_ylabel("Embedding Model", fontsize=12)

    plt.tight_layout()
    fig.savefig(OUT / "rq1_embedding_heatmap.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT / 'rq1_embedding_heatmap.pdf'}")


# ── RQ1: cosine vs. euclidean median APFD per embedding model ─────────────
def plot_rq1_cosine_vs_euclidean(rq2_df):
    falcon = rq2_df[rq2_df["family"] == "FALCON"].copy()
    falcon["model"] = falcon["method"].str.replace("FALCON-", "", regex=False) \
        .str.rsplit("-", n=1).str[0]
    falcon["metric"] = falcon["method"].str.rsplit("-", n=1).str[1]

    models = sorted(falcon["model"].unique())
    cosine_apfd = [falcon[(falcon["model"] == m) & (falcon["metric"] == "cosine")]["apfd"].iloc[0]
                    for m in models]
    euclidean_apfd = [falcon[(falcon["model"] == m) & (falcon["metric"] == "euclidean")]["apfd"].iloc[0]
                        for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, cosine_apfd, width, label="Cosine Similarity",
                    color="#3498db", alpha=0.8, edgecolor="black", linewidth=1.5)
    bars2 = ax.bar(x + width / 2, euclidean_apfd, width, label="Euclidean Distance",
                    color="#e67e22", alpha=0.8, edgecolor="black", linewidth=1.5, hatch="///")

    ax.set_xlabel("Embedding Model", fontsize=12)
    ax.set_ylabel("Median APFD", fontsize=12)
    ax.set_title("Distance Metric Comparison: Cosine vs Euclidean", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    all_vals = cosine_apfd + euclidean_apfd
    ax.set_ylim(min(all_vals) - 0.02, max(all_vals) + 0.05)

    for bar in list(bars1) + list(bars2):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.002,
                 f"{height:.3f}", ha="center", va="bottom", fontsize=8)

    for i, (cos, euc) in enumerate(zip(cosine_apfd, euclidean_apfd)):
        if cos > euc:
            ax.plot([i - width / 2], [cos + 0.005], marker="*", color="gold", markersize=15)

    plt.tight_layout()
    fig.savefig(OUT / "rq1_cosine_vs_euclidean.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT / 'rq1_cosine_vs_euclidean.pdf'}")


def main():
    df = load_data()
    plot_rq3_1_effectiveness(df)
    plot_rq1_embedding_comparison(df)
    rq2_df = build_rq2_table(df)
    plot_rq2(rq2_df)
    plot_rq1_heatmap(df)
    plot_rq1_cosine_vs_euclidean(rq2_df)


if __name__ == "__main__":
    main()

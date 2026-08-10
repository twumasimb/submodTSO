import csv
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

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

BASE = os.path.dirname(os.path.abspath(__file__))
STM_DIR = os.path.join(BASE, "Results/STM/Evaluation/Project")
OUT_DIR = os.path.join(BASE, "Results/STM_FDR_Embedding_Comparison")

SUBFUNCTIONS = {
    "facility_location": "Facility Location",
    "log_determinant":   "Log-Determinant",
    "graph_cut":         "Graph-Cut",
}

MODELS = ["codebert", "graphcodebert", "starencoder", "unixcoder"]
MODEL_LABELS = ["CodeBERT", "GraphCodeBERT", "StarEncoder", "UniXCoder"]

DISTANCES = ["cosine", "euclidean"]
DISTANCE_COLORS = {"cosine": "#4472C4", "euclidean": "#C0504D"}  # Blue, Red

PROJECTS = [
    "Chart", "Cli", "Codec", "Collections", "Compress", "Csv",
    "Gson", "JacksonCore", "JacksonDatabind", "JacksonXml",
    "Jsoup", "JxPath", "Lang", "Math", "Mockito", "Time",
]

BUDGETS = [25, 50, 75]


def read_summary_csv(subfunc, budget, distance):
    """Read the Summary_{distance}_stats.csv and return per-model FDR means across projects.

    Returns per_model dict mapping model name -> list of FDR values.
    Models whose columns are absent in the CSV are mapped to an empty list.
    """
    filepath = os.path.join(
        STM_DIR, subfunc, f"{budget}_budget", f"Summary_{distance}_stats.csv"
    )
    per_model = {m: [] for m in MODELS}
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row["project"]:
                continue
            for model in MODELS:
                col = f"fdr_mean_{model}"
                if col in row:
                    per_model[model].append(float(row[col]))
    return per_model


def create_fdr_embedding_plot(budget, out_path):
    """Create a 3-panel bar plot comparing embedding models across submodular functions."""
    n_subfuncs = len(SUBFUNCTIONS)
    n_models = len(MODELS)
    n_distances = len(DISTANCES)

    fig, axes = plt.subplots(1, n_subfuncs, figsize=(14, 4.5), sharey=True)

    width = 0.35
    x = np.arange(n_models)

    for ax_idx, (subfunc_key, subfunc_label) in enumerate(SUBFUNCTIONS.items()):
        ax = axes[ax_idx]
        for d_idx, dist in enumerate(DISTANCES):
            per_model = read_summary_csv(subfunc_key, budget, dist)
            medians = []
            stds = []
            for model in MODELS:
                vals = per_model[model]
                if vals:
                    arr = np.array(vals)
                    medians.append(np.median(arr))
                    stds.append(np.std(arr))
                else:
                    medians.append(0)
                    stds.append(0)

            offset = (d_idx - 0.5) * width
            ax.bar(
                x + offset,
                medians,
                width,
                label=dist.capitalize() if ax_idx == 0 else None,
                color=DISTANCE_COLORS[dist],
                yerr=stds,
                capsize=3,
                error_kw={"linewidth": 1.0},
            )

        ax.set_title(subfunc_label, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(MODEL_LABELS, rotation=30, ha="right")
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.3, linewidth=0.5)
        ax.tick_params(axis="x", length=0)

    axes[0].set_ylabel("FDR (median)")

    # Shared legend at the top center
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center",
        ncol=n_distances, frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    pdf_path = out_path.replace(".png", ".pdf")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Created: {out_path}")
    print(f"Created: {pdf_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    for budget in BUDGETS:
        out_path = os.path.join(OUT_DIR, f"FDR_Embedding_Comparison_{budget}_budget.png")
        create_fdr_embedding_plot(budget, out_path)

    print(f"\nDone! All files created in: {OUT_DIR}")


if __name__ == "__main__":
    main()

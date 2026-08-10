#!/usr/bin/env python3
"""
generate_fdr_by_testsize.py

Generates a grouped bar chart showing FDR (Median across projects) grouped by
Test Suite Size (Small / Medium / Large) for each budget level (25%, 50%, 75%).

Methods compared: STM_FL (Facility Location), STM_LD (Log-Determinant),
                  STM_GC (Graph-Cut), LTM.

Uses UniXCoder with cosine similarity from Summary_cosine_stats.csv.
For STM (single run), uses fdr_mean_unixcoder (identical to the single-run value).
"""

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
STM_FL_DIR = os.path.join(BASE, "Results/STM/Evaluation/Project/facility_location")
STM_LD_DIR = os.path.join(BASE, "Results/STM/Evaluation/Project/log_determinant")
STM_GC_DIR = os.path.join(BASE, "Results/STM/Evaluation/Project/graph_cut")
LTM_DIR = os.path.join(BASE, "Results/LTM/Evaluation/Project")

PROJECTS = [
    "Chart", "Cli", "Codec", "Collections", "Compress", "Csv",
    "Gson", "JacksonCore", "JacksonDatabind", "JacksonXml",
    "Jsoup", "JxPath", "Lang", "Math", "Mockito", "Time"
]

BUDGETS = [25, 50, 75]

# Test Suite Size (KLoC) from Table 1 in the paper
TEST_SIZE_KLOC = {
    "Chart": 41, "Cli": 4, "Codec": 15, "Collections": 38,
    "Compress": 29, "Csv": 7, "Gson": 20, "JacksonCore": 45,
    "JacksonDatabind": 72, "JacksonXml": 10, "Jsoup": 13,
    "JxPath": 6, "Lang": 61, "Math": 73, "Mockito": 36, "Time": 56,
}

# Categorize projects by test suite size
SIZE_GROUPS = {
    "Small\n(<15 KLoC)": [p for p in PROJECTS if TEST_SIZE_KLOC[p] < 15],
    "Medium\n(15\u201340 KLoC)": [p for p in PROJECTS if 15 <= TEST_SIZE_KLOC[p] <= 40],
    "Large\n(>40 KLoC)": [p for p in PROJECTS if TEST_SIZE_KLOC[p] > 40],
}


def read_summary_data(base_dir, budget):
    """Read Summary_cosine_stats.csv and return fdr_mean_unixcoder per project."""
    filepath = os.path.join(base_dir, f"{budget}_budget", "Summary_cosine_stats.csv")
    data = {}
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            project = row["project"].strip()
            if not project or project not in PROJECTS:
                continue
            data[project] = float(row["fdr_mean_unixcoder"])
    return data


def compute_group_medians(project_fdr):
    """Compute median FDR within each size group."""
    medians = {}
    counts = {}
    for group_name, projects in SIZE_GROUPS.items():
        values = [project_fdr[p] for p in projects if p in project_fdr]
        if values:
            medians[group_name] = np.median(values)
            counts[group_name] = len(values)
        else:
            medians[group_name] = 0.0
            counts[group_name] = 0
    return medians, counts


def create_plot(all_data, out_path):
    """Create the 3-panel grouped bar chart (one panel per budget)."""
    methods = ["Facility Location", "Log-Determinant", "Graph-Cut", "LTM"]
    method_keys = ["stm_fl", "stm_ld", "stm_gc", "ltm"]
    colors = ["#2ecc71", "#3498db", "#9024c2", "#e74c3c"]
    group_names = list(SIZE_GROUPS.keys())

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    # fig.suptitle("FDR (Median across projects) by Test Suite Size",
    #              fontsize=15, fontweight="bold", y=1.02)

    for ax_idx, budget in enumerate(BUDGETS):
        ax = axes[ax_idx]
        x = np.arange(len(group_names))
        width = 0.18
        n_methods = len(methods)

        for i, (method, method_key, color) in enumerate(
                zip(methods, method_keys, colors)):
            offset = (i - (n_methods - 1) / 2) * width
            vals = [all_data[(budget, method_key)][g] for g in group_names]
            bars = ax.bar(x + offset, vals, width, label=method, color=color,
                          edgecolor="white", linewidth=0.5)

            # Add value labels on top of bars
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.015,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=8)

        # Build x-tick labels with sample size included
        counts = all_data[(budget, "counts")]
        xlabels = []
        for group_name in group_names:
            xlabels.append(f"{group_name}\nn={counts[group_name]}")

        ax.set_title(f"{budget}% Budget", fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.set_yticks(np.arange(0, 1.1, 0.2))
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if ax_idx == 0:
            ax.set_ylabel("FDR (Median across projects)", fontsize=12)

    # Shared legend at the top
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), ncol=len(methods),
               frameon=False, fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Save PNG and PDF
    plt.savefig(out_path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"Created: {out_path}")
    print(f"Created: {out_path.replace('.pdf', '.png')}")


def main():
    method_dirs = {
        "stm_fl": STM_FL_DIR,
        "stm_ld": STM_LD_DIR,
        "stm_gc": STM_GC_DIR,
        "ltm": LTM_DIR,
    }

    all_data = {}

    for budget in BUDGETS:
        for method_key, base_dir in method_dirs.items():
            project_fdr = read_summary_data(base_dir, budget)
            medians, counts = compute_group_medians(project_fdr)
            all_data[(budget, method_key)] = medians
            all_data[(budget, "counts")] = counts

            # Print values for verification
            print(f"\n{method_key.upper()} {budget}% budget:")
            for group_name in SIZE_GROUPS:
                projects = SIZE_GROUPS[group_name]
                vals = {p: project_fdr.get(p, float("nan")) for p in projects}
                print(f"  {group_name.replace(chr(10), ' ')}: "
                      f"median={medians[group_name]:.4f}, "
                      f"projects={vals}")

    out_dir = os.path.join(BASE, "Results/UniXCoder_Results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "FDR_Median_by_TestSize.pdf")
    create_plot(all_data, out_path)

    print("\nDone!")


if __name__ == "__main__":
    main()

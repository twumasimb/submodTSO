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
OUT_DIR = os.path.join(BASE, "Results/UniXCoder_Results_NoChange")

PROJECTS = [
    "Chart", "Cli", "Codec", "Collections", "Compress", "Csv",
    "Gson", "JacksonCore", "JacksonDatabind", "JacksonXml",
    "Jsoup", "JxPath", "Lang", "Math", "Mockito", "Time"
]

BUDGETS = [25, 50, 75]


def read_data(base_dir, budget, metric="fdr"):
    """Read summary CSV for UniXCoder cosine only."""
    prefix = "fdr_mean" if metric == "fdr" else "time_mean"
    filename = "Summary_cosine_stats.csv"
    filepath = os.path.join(base_dir, f"{budget}_budget", filename)

    data = {}
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            project = row["project"]
            if not project:
                continue
            col = f"{prefix}_unixcoder"
            data[project] = float(row[col])
    return data


def read_ltm_std(budget, metric="fdr"):
    """Read LTM standard deviation for UniXCoder cosine."""
    prefix = "fdr_std" if metric == "fdr" else "time_std"
    filename = "Summary_cosine_stats.csv"
    filepath = os.path.join(LTM_DIR, f"{budget}_budget", filename)

    data = {}
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            project = row["project"]
            if not project:
                continue
            col = f"{prefix}_unixcoder"
            val = row[col]
            data[project] = float(val) if val else 0.0
    return data


def compute_statistics(data):
    """Compute descriptive statistics across projects."""
    values = [data[p] for p in PROJECTS if p in data]
    arr = np.array(values)
    return {
        "Min": np.min(arr),
        "25% Quantile": np.percentile(arr, 25),
        "Mean": np.mean(arr),
        "Median": np.median(arr),
        "75% Quantile": np.percentile(arr, 75),
        "Max": np.max(arr),
    }


def format_val(val, is_best=False, decimals=2, std=None):
    """Format a value, marking best with asterisks and optionally showing std."""
    s = f"{val:.{decimals}f}"
    if std is not None:
        s += f" +/- {std:.{decimals}f}"
    if is_best:
        s = f"*{s}*"
    return s


def build_summary_table(all_data, ltm_std_data, metric="fdr"):
    """Build summary table comparing STM_FL, STM_LD, STM_GC, LTM across budgets for UniXCoder.
    No percentage change; LTM values include standard deviation."""
    higher_is_better = (metric == "fdr")
    decimals = 2 if metric == "fdr" else 4
    metric_label = "FDR" if metric == "fdr" else "Minimization Time (seconds)"
    best_word = "highest" if higher_is_better else "lowest"

    # Column headers
    proj_width = max(len("Project"), max(len(p) for p in PROJECTS), len("75% Quantile"), len("Statistics"))
    col_width = 22 if metric == "fdr" else 22

    lines = []

    # Method display names
    method_names = ["Facility Location", "Log-Determinant", "Graph-Cut", "LTM"]

    # Title
    title = f"TABLE: {metric_label} for UniXCoder (Cosine) - Facility Location vs Log-Determinant vs Graph-Cut vs LTM across budget sizes"
    title2 = f"The {best_word} results per row are marked with *asterisks*. LTM values show mean +/- std (10 runs)."
    lines.append(title)
    lines.append(title2)
    lines.append("")

    # Header row 1: budget sizes
    header1 = f"{'Project':<{proj_width}}"
    for budget in BUDGETS:
        span = col_width * 4
        header1 += f"  {f'{budget}%':^{span}}"
    lines.append(header1)

    # Header row 2: method names
    header2 = f"{'':<{proj_width}}"
    for _ in BUDGETS:
        for name in method_names:
            header2 += f"{name:>{col_width}}"
        header2 += "  "
    lines.append(header2)

    # Separator
    total_width = proj_width + 2 + (col_width * 4 + 2) * len(BUDGETS)
    lines.append("-" * total_width)

    # Project rows
    for project in PROJECTS:
        row = f"{project:<{proj_width}}"
        for budget in BUDGETS:
            vals = [
                all_data[(budget, "stm_fl")][project],
                all_data[(budget, "stm_ld")][project],
                all_data[(budget, "stm_gc")][project],
                all_data[(budget, "ltm")][project],
            ]
            best_val = max(vals) if higher_is_better else min(vals)
            for i, v in enumerate(vals):
                is_best = (v == best_val)
                # Add std for LTM (index 3)
                std = ltm_std_data[budget].get(project) if i == 3 else None
                s = format_val(v, is_best, decimals, std=std)
                row += f"  {s:>{col_width}}" if i == 0 else f"{s:>{col_width}}"
        lines.append(row)

    # Statistics separator
    lines.append("-" * total_width)
    lines.append(f"{'Statistics':<{proj_width}}")

    # Compute stats for each (budget, method) combination
    stats = {}
    for budget in BUDGETS:
        for method in ["stm_fl", "stm_ld", "stm_gc", "ltm"]:
            stats[(budget, method)] = compute_statistics(all_data[(budget, method)])

    # Compute stats for LTM std values
    ltm_std_stats = {}
    for budget in BUDGETS:
        std_values = [ltm_std_data[budget][p] for p in PROJECTS if p in ltm_std_data[budget]]
        ltm_std_stats[budget] = {
            "Min": np.min(std_values),
            "25% Quantile": np.percentile(std_values, 25),
            "Mean": np.mean(std_values),
            "Median": np.median(std_values),
            "75% Quantile": np.percentile(std_values, 75),
            "Max": np.max(std_values),
        }

    stat_names = ["Min", "25% Quantile", "Mean", "Median", "75% Quantile", "Max"]
    for stat_name in stat_names:
        row = f"{stat_name:<{proj_width}}"
        for budget in BUDGETS:
            vals = [
                stats[(budget, "stm_fl")][stat_name],
                stats[(budget, "stm_ld")][stat_name],
                stats[(budget, "stm_gc")][stat_name],
                stats[(budget, "ltm")][stat_name],
            ]
            best_val = max(vals) if higher_is_better else min(vals)
            for i, v in enumerate(vals):
                is_best = (v == best_val)
                std = ltm_std_stats[budget][stat_name] if i == 3 else None
                s = format_val(v, is_best, decimals, std=std)
                row += f"  {s:>{col_width}}" if i == 0 else f"{s:>{col_width}}"
        lines.append(row)

    lines.append("-" * total_width)
    return "\n".join(lines)


def create_fdr_bar_plot(all_data, out_path):
    """Create vertical bar plot for FDR with median across projects."""
    methods = ["Facility Location", "Log-Determinant", "Graph-Cut", "LTM"]
    method_keys = ["stm_fl", "stm_ld", "stm_gc", "ltm"]
    colors = ["#2ecc71", "#3498db", "#9024c2", "#e74c3c"]

    medians = {budget: [] for budget in BUDGETS}
    std_errors = {budget: [] for budget in BUDGETS}
    for budget in BUDGETS:
        for method_key in method_keys:
            values = [all_data[(budget, method_key)][p] for p in PROJECTS]
            medians[budget].append(np.median(values))
            std_errors[budget].append(np.std(values) / np.sqrt(len(values)))

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(BUDGETS)) * 1.5
    width = 0.25

    for i, (method, color) in enumerate(zip(methods, colors)):
        values = [medians[budget][i] for budget in BUDGETS]
        errors = [std_errors[budget][i] for budget in BUDGETS]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, values, width, label=method, color=color,
                     yerr=errors, capsize=4, error_kw={'linewidth': 1.5})
        for bar, val, err in zip(bars, values, errors):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + err + 0.01,
                   f'{val:.2f}', ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Budget Size (%)', fontsize=12)
    ax.set_ylabel('FDR (Median across projects)', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{b}%' for b in BUDGETS])
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=len(methods), frameon=False)
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    pdf_path = out_path.replace('.png', '.pdf')
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"Created: {out_path}")
    print(f"Created: {pdf_path}")


def create_mt_bar_plot(all_data, out_path):
    """Create horizontal bar plot for Minimization Time with average across projects."""
    methods = ["Facility Location", "Log-Determinant", "Graph-Cut", "LTM"]
    method_keys = ["stm_fl", "stm_ld", "stm_gc", "ltm"]
    colors = ["#2ecc71", "#3498db", "#9024c2", "#e74c3c"]

    averages = {budget: [] for budget in BUDGETS}
    std_errors = {budget: [] for budget in BUDGETS}
    for budget in BUDGETS:
        for method_key in method_keys:
            values = [all_data[(budget, method_key)][p] for p in PROJECTS]
            averages[budget].append(np.mean(values))
            std_errors[budget].append(np.std(values) / np.sqrt(len(values)))

    fig, ax = plt.subplots(figsize=(10, 6))

    y = np.arange(len(BUDGETS)) * 1.5
    height = 0.25

    for i, (method, color) in enumerate(zip(methods, colors)):
        values = [averages[budget][i] for budget in BUDGETS]
        errors = [std_errors[budget][i] for budget in BUDGETS]
        offset = (i - 1) * height
        bars = ax.barh(y + offset, values, height, label=method, color=color,
                      xerr=errors, capsize=4, error_kw={'linewidth': 1.5})
        for bar, val, err in zip(bars, values, errors):
            ax.text(bar.get_width() + err + 0.5, bar.get_y() + bar.get_height()/2,
                   f'{val:.2f}', ha='left', va='center', fontsize=9)

    ax.set_ylabel('Budget Size (%)', fontsize=12)
    ax.set_xlabel('Minimization Time (seconds, Average across projects)', fontsize=12)
    ax.set_yticks(y)
    ax.set_yticklabels([f'{b}%' for b in BUDGETS])
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=len(methods), frameon=False)
    ax.grid(axis='x', alpha=0.3)

    max_val_with_error = max([averages[budget][i] + std_errors[budget][i]
                               for budget in BUDGETS for i in range(len(methods))])
    ax.set_xlim(0, max_val_with_error * 1.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    pdf_path = out_path.replace('.png', '.pdf')
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"Created: {out_path}")
    print(f"Created: {pdf_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Read all data for FDR
    fdr_data = {}
    for budget in BUDGETS:
        fdr_data[(budget, "stm_fl")] = read_data(STM_FL_DIR, budget, metric="fdr")
        fdr_data[(budget, "stm_ld")] = read_data(STM_LD_DIR, budget, metric="fdr")
        fdr_data[(budget, "stm_gc")] = read_data(STM_GC_DIR, budget, metric="fdr")
        fdr_data[(budget, "ltm")] = read_data(LTM_DIR, budget, metric="fdr")

    # Read LTM std for FDR
    ltm_fdr_std = {}
    for budget in BUDGETS:
        ltm_fdr_std[budget] = read_ltm_std(budget, metric="fdr")

    # Read all data for Time
    time_data = {}
    for budget in BUDGETS:
        time_data[(budget, "stm_fl")] = read_data(STM_FL_DIR, budget, metric="time")
        time_data[(budget, "stm_ld")] = read_data(STM_LD_DIR, budget, metric="time")
        time_data[(budget, "stm_gc")] = read_data(STM_GC_DIR, budget, metric="time")
        time_data[(budget, "ltm")] = read_data(LTM_DIR, budget, metric="time")

    # Read LTM std for Time
    ltm_time_std = {}
    for budget in BUDGETS:
        ltm_time_std[budget] = read_ltm_std(budget, metric="time")

    # Generate FDR summary table
    fdr_table = build_summary_table(fdr_data, ltm_fdr_std, metric="fdr")
    fdr_file = os.path.join(OUT_DIR, "FDR_UniXCoder_Summary.txt")
    with open(fdr_file, "w") as f:
        f.write(fdr_table + "\n")
    print(f"Created: {fdr_file}")

    # Generate Time summary table
    time_table = build_summary_table(time_data, ltm_time_std, metric="time")
    time_file = os.path.join(OUT_DIR, "MT_UniXCoder_Summary.txt")
    with open(time_file, "w") as f:
        f.write(time_table + "\n")
    print(f"Created: {time_file}")

    # Create bar plots
    create_fdr_bar_plot(fdr_data, os.path.join(OUT_DIR, "FDR_UniXCoder_BarPlot.png"))
    create_mt_bar_plot(time_data, os.path.join(OUT_DIR, "MT_UniXCoder_BarPlot.png"))

    print("\nDone! All files created in:", OUT_DIR)


if __name__ == "__main__":
    main()

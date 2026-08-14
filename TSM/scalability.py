import csv
import os
import numpy as np
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
STM_FL_DIR = os.path.join(BASE, "Results/STM/Evaluation/Project/facility_location")
STM_LD_DIR = os.path.join(BASE, "Results/STM/Evaluation/Project/log_determinant")
STM_GC_DIR = os.path.join(BASE, "Results/STM/Evaluation/Project/graph_cut")
LTM_DIR = os.path.join(BASE, "Results/LTM/Evaluation/Project")
OUT_DIR = os.path.join(BASE, "Results/Scalability")

# Projects ordered by increasing test case count
PROJECTS_ORDERED = [
    "JacksonXml",   # 152 test cases
    "JxPath",       # 250 test cases
    "Jsoup",        # 494 test cases
    "Collections",  # 1,040 test cases
    "Math",         # 2,078 test cases
    "Time",         # 3,918 test cases
]

# Test case counts for each project
TEST_CASES = {
    "JacksonXml": 152,
    "JxPath": 250,
    "Jsoup": 494,
    "Collections": 1040,
    "Math": 2078,
    "Time": 3918,
}

BUDGETS = [25, 50, 75]


def read_time_data(base_dir, budget, model="unixcoder", metric_type="cosine"):
    """Read time data (mean and std) from summary CSV for a specific budget and model."""
    filename = f"Summary_{metric_type}_stats.csv"
    filepath = os.path.join(base_dir, f"{budget}_budget", filename)

    data = {}
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            project = row["project"]
            if not project:
                continue
            mean_col = f"time_mean_{model}"
            std_col = f"time_std_{model}"
            if mean_col in row:
                mean_val = row[mean_col]
                std_val = row.get(std_col, "")  # Get std or empty string
                if mean_val:  # Only check if mean exists
                    data[project] = {
                        'mean': float(mean_val),
                        'std': float(std_val) if std_val else 0.0  # Default to 0 if missing
                    }
    return data


def create_scalability_plot_single(time_data, budget, out_path):
    """Create a line plot showing time vs test cases for a single budget with all approaches."""
    test_cases = [TEST_CASES[p] for p in PROJECTS_ORDERED]

    fig, ax = plt.subplots(figsize=(12, 7))

    # Colors and markers for each approach
    approaches = ["stm_fl", "stm_ld", "stm_gc", "ltm"]
    labels = ["Facility Location", "Log-Determinant", "Graph-Cut", "LTM"]
    colors = ["#2ecc71", "#3498db", "#9024c2", "#e74c3c"]  # Green, Blue, Purple, Red
    markers = ['o', 's', '^', 'D']

    # Plot each approach with error bars
    for approach, label, color, marker in zip(approaches, labels, colors, markers):
        times_mean = [time_data[(budget, approach)][p]['mean'] for p in PROJECTS_ORDERED]
        times_std = [time_data[(budget, approach)][p]['std'] for p in PROJECTS_ORDERED]
        ax.errorbar(test_cases, times_mean, yerr=times_std, marker=marker,
                   linewidth=2.5, markersize=8, color=color, label=label,
                   capsize=6, capthick=2, elinewidth=2, alpha=0.85)

    # Add project labels at the top
    max_times = []
    for i, project in enumerate(PROJECTS_ORDERED):
        max_time = max([time_data[(budget, approach)][project]['mean'] +
                       time_data[(budget, approach)][project]['std']
                       for approach in approaches])
        max_times.append(max_time)
        ax.annotate(project, (test_cases[i], max_time),
                   textcoords="offset points", xytext=(0, 10),
                   ha='center', fontsize=9)

    ax.set_xlabel('Number of Test Cases', fontsize=12)
    ax.set_ylabel('Minimization Time (seconds)', fontsize=12)
    ax.set_title(f'Scalability Analysis - {budget}% Budget (UniXCoder)', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=4, fontsize=10)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    # Save PDF version
    pdf_path = out_path.replace('.png', '.pdf')
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"Created: {out_path}")
    print(f"Created: {pdf_path}")


def create_scalability_plot_combined(time_data, out_path):
    """Create subplots showing time vs test cases for all budgets with all approaches."""
    test_cases = [TEST_CASES[p] for p in PROJECTS_ORDERED]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Colors and markers for each approach
    approaches = ["stm_fl", "stm_ld", "stm_gc", "ltm"]
    labels = ["Facility Location", "Log-Determinant", "Graph-Cut", "LTM"]
    colors = ["#2ecc71", "#3498db", "#9024c2", "#e74c3c"]  # Green, Blue, Purple, Red
    markers = ['o', 's', '^', 'D']

    # Plot each budget in a separate subplot
    for idx, budget in enumerate(BUDGETS):
        ax = axes[idx]

        # Plot each approach with error bars
        for approach, label, color, marker in zip(approaches, labels, colors, markers):
            times_mean = [time_data[(budget, approach)][p]['mean'] for p in PROJECTS_ORDERED]
            times_std = [time_data[(budget, approach)][p]['std'] for p in PROJECTS_ORDERED]
            ax.errorbar(test_cases, times_mean, yerr=times_std, marker=marker,
                       linewidth=2, markersize=6, color=color, label=label,
                       capsize=5, capthick=1.5, elinewidth=1.5, alpha=0.85)

        ax.set_xlabel('Number of Test Cases', fontsize=11)
        ax.set_ylabel('Minimization Time (seconds)', fontsize=11)
        ax.set_title(f'{budget}% Budget', fontsize=12)
        ax.grid(True, alpha=0.3)

    # Single shared legend at top, horizontal
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=4, fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    # Save PDF version
    pdf_path = out_path.replace('.png', '.pdf')
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"Created: {out_path}")
    print(f"Created: {pdf_path}")


def create_scalability_table(time_data, out_path):
    """Create a summary table showing time for each project, budget, and approach."""
    lines = []
    lines.append("Scalability Analysis - Minimization Time (seconds)")
    lines.append("UniXCoder - Cosine Similarity")
    lines.append("")

    approaches = ["stm_fl", "stm_ld", "stm_gc", "ltm"]
    labels = ["Facility Location", "Log-Determinant", "Graph-Cut", "LTM"]

    # For each budget, create a separate section
    for budget in BUDGETS:
        lines.append(f"\n{'='*100}")
        lines.append(f"{budget}% Budget")
        lines.append('='*100)

        # Header
        col_width = 20
        header = f"{'Project':<15} {'Test Cases':>12}"
        for label in labels:
            header += f"  {label:>{col_width}}"
        lines.append(header)
        lines.append("-" * 120)

        # Project rows
        for project in PROJECTS_ORDERED:
            row = f"{project:<15} {TEST_CASES[project]:>12}"
            for approach in approaches:
                time = time_data[(budget, approach)][project]['mean']
                row += f"  {time:>{col_width}.2f}"
            lines.append(row)

        lines.append("-" * 120)

        # Statistics
        lines.append("\nStatistics across projects:")
        stat_names = ["Mean", "Median", "Min", "Max", "Std Dev"]

        for stat_name in stat_names:
            row = f"{stat_name:<15} {'':<12}"
            for approach in approaches:
                times = [time_data[(budget, approach)][p]['mean'] for p in PROJECTS_ORDERED]
                if stat_name == "Mean":
                    val = np.mean(times)
                elif stat_name == "Median":
                    val = np.median(times)
                elif stat_name == "Min":
                    val = np.min(times)
                elif stat_name == "Max":
                    val = np.max(times)
                elif stat_name == "Std Dev":
                    val = np.std(times)
                row += f"  {val:>{col_width}.2f}"
            lines.append(row)

    # Write to file
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Created: {out_path}")


def main():
    # Create output directory
    os.makedirs(OUT_DIR, exist_ok=True)

    # Read time data for all budgets and all approaches
    time_data = {}
    for budget in BUDGETS:
        time_data[(budget, "stm_fl")] = read_time_data(STM_FL_DIR, budget, model="unixcoder", metric_type="cosine")
        time_data[(budget, "stm_ld")] = read_time_data(STM_LD_DIR, budget, model="unixcoder", metric_type="cosine")
        time_data[(budget, "stm_gc")] = read_time_data(STM_GC_DIR, budget, model="unixcoder", metric_type="cosine")
        time_data[(budget, "ltm")] = read_time_data(LTM_DIR, budget, model="unixcoder", metric_type="cosine")

    # Create individual plots for each budget
    for budget in BUDGETS:
        out_path = os.path.join(OUT_DIR, f"Scalability_{budget}pct_Budget.png")
        create_scalability_plot_single(time_data, budget, out_path)

    # Create combined plot
    combined_path = os.path.join(OUT_DIR, "Scalability_All_Budgets.png")
    create_scalability_plot_combined(time_data, combined_path)

    # Create summary table
    table_path = os.path.join(OUT_DIR, "Scalability_Summary.txt")
    create_scalability_table(time_data, table_path)

    print("\nDone! All files created in:", OUT_DIR)


if __name__ == "__main__":
    main()

import csv
import os
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
STM_DIR = os.path.join(BASE, "Results/STM/Evaluation/Project/facility_location")
LTM_DIR = os.path.join(BASE, "Results/LTM/Evaluation/Project")
OUT_DIR = os.path.join(BASE, "Results/Summary")

# Subdirectories for organized output
STM_OUT_DIR = os.path.join(OUT_DIR, "STM")
LTM_OUT_DIR = os.path.join(OUT_DIR, "LTM")
COMPARISON_FDR_DIR = os.path.join(OUT_DIR, "STM_vs_LTM", "FDR")
COMPARISON_TIME_DIR = os.path.join(OUT_DIR, "STM_vs_LTM", "Time")

PROJECTS = [
    "Chart", "Cli", "Codec", "Collections", "Compress", "Csv",
    "Gson", "JacksonCore", "JacksonDatabind", "JacksonXml",
    "Jsoup", "JxPath", "Lang", "Math", "Mockito", "Time"
]

MODELS = ["CodeBERT", "GraphCodeBERT", "UniXCoder", "StarEncoder"]
DISTANCES = ["Cosine", "Euclidean"]
BUDGETS = [25, 50, 75]


def read_stm_data(budget, metric="fdr"):
    """Read STM facility_location summary CSVs (cosine + euclidean) for a given budget."""
    prefix = "fdr_mean" if metric == "fdr" else "time_mean"
    data = {}
    for dist_key in ["cosine", "euclidean"]:
        filename = f"Summary_{dist_key}_stats.csv"
        filepath = os.path.join(STM_DIR, f"{budget}_budget", filename)

        with open(filepath, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                project = row["project"]
                if not project:
                    continue
                if project not in data:
                    data[project] = {}
                for model_key in ["codebert", "graphcodebert", "unixcoder", "starencoder"]:
                    col = f"{prefix}_{model_key}"
                    data[project][(model_key, dist_key)] = float(row[col])
    return data


def read_ltm_data(budget, metric="fdr"):
    """Read LTM summary CSVs (cosine + euclidean) for a given budget."""
    prefix = "fdr_mean" if metric == "fdr" else "time_mean"
    data = {}
    for dist_key in ["cosine", "euclidean"]:
        filename = f"Summary_{dist_key}_stats.csv"
        filepath = os.path.join(LTM_DIR, f"{budget}_budget", filename)

        with open(filepath, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                project = row["project"]
                if not project:
                    continue
                if project not in data:
                    data[project] = {}
                for model_key in ["codebert", "graphcodebert", "unixcoder", "starencoder"]:
                    col = f"{prefix}_{model_key}"
                    data[project][(model_key, dist_key)] = float(row[col])
    return data


def compute_statistics(data, col_keys):
    """Compute descriptive statistics for each column across projects."""
    stats = {}
    for key in col_keys:
        values = [data[p][key] for p in PROJECTS if key in data[p]]
        arr = np.array(values)
        stats[key] = {
            "Min": np.min(arr),
            "25% Quantile": np.percentile(arr, 25),
            "Mean": np.mean(arr),
            "Median": np.median(arr),
            "75% Quantile": np.percentile(arr, 75),
            "Max": np.max(arr),
        }
    return stats


def format_val(val, is_best=False, decimals=2):
    """Format a value, marking best with asterisks for txt."""
    s = f"{val:.{decimals}f}"
    if is_best:
        s = f"*{s}*"
    return s


def build_table(data, approach_name, budget, col_keys, metric="fdr"):
    """Build a formatted text table.

    metric: "fdr" (higher is better) or "time" (lower is better)
    """
    model_map = {
        "codebert": "CodeBERT",
        "graphcodebert": "GraphCodeBERT",
        "unixcoder": "UniXCoder",
        "starencoder": "StarEncoder",
    }

    higher_is_better = (metric == "fdr")
    decimals = 2 if metric == "fdr" else 4
    metric_label = "FDR" if metric == "fdr" else "Minimization Time (seconds)"
    best_word = "highest" if higher_is_better else "lowest"

    # Compute statistics
    stats = compute_statistics(data, col_keys)
    stat_names = ["Min", "25% Quantile", "Mean", "Median", "75% Quantile", "Max"]

    # Determine column widths
    proj_width = max(len("Project"), max(len(p) for p in PROJECTS), len("75% Quantile"), len("Statistics"))

    # Build all rows for width calculation
    all_rows = []

    # Project rows
    for project in PROJECTS:
        row_vals = []
        vals = [data[project][k] for k in col_keys]
        best_val = max(vals) if higher_is_better else min(vals)
        for k in col_keys:
            v = data[project][k]
            is_best = (v == best_val)
            row_vals.append(format_val(v, is_best, decimals))
        all_rows.append((project, row_vals))

    # Stats rows
    for stat_name in stat_names:
        row_vals = []
        vals = [stats[k][stat_name] for k in col_keys]
        best_val = max(vals) if higher_is_better else min(vals)
        for k in col_keys:
            v = stats[k][stat_name]
            is_best = (v == best_val)
            row_vals.append(format_val(v, is_best, decimals))
        all_rows.append((stat_name, row_vals))

    # Calculate column widths
    col_width = max(len("Euclidean"), max(len(v) for _, vals in all_rows for v in vals)) + 1
    col_width = max(col_width, 9)  # minimum width

    # Build output
    lines = []

    # Title
    title = f"TABLE: Results and descriptive statistics of {metric_label} of {approach_name} across projects"
    title2 = f"for the {budget}% minimization budget. The {best_word} results are marked with *asterisks*."
    lines.append(title)
    lines.append(title2)
    lines.append("")

    # Header row 1: model names spanning 2 columns each
    header1 = f"{'Project':<{proj_width}}"
    for model_key in ["codebert", "graphcodebert", "unixcoder", "starencoder"]:
        name = model_map[model_key]
        span = col_width * 2
        header1 += f"  {name:^{span}}"
    lines.append(header1)

    # Header row 2: distance metrics
    header2 = f"{'':<{proj_width}}"
    for _ in range(4):
        header2 += f"  {'Cosine':>{col_width}}{'Euclidean':>{col_width}}"
    lines.append(header2)

    # Separator
    total_width = proj_width + 2 + (col_width * 2 + 2) * 4
    lines.append("-" * total_width)

    # Project rows
    for project in PROJECTS:
        vals = [data[project][k] for k in col_keys]
        best_val = max(vals) if higher_is_better else min(vals)
        row = f"{project:<{proj_width}}"
        for i, k in enumerate(col_keys):
            v = data[project][k]
            is_best = (v == best_val)
            s = format_val(v, is_best, decimals)
            row += f"  {s:>{col_width}}" if i % 2 == 0 else f"{s:>{col_width}}"
        lines.append(row)

    # Statistics separator
    lines.append("-" * total_width)
    lines.append(f"{'Statistics':<{proj_width}}")

    for stat_name in stat_names:
        vals = [stats[k][stat_name] for k in col_keys]
        best_val = max(vals) if higher_is_better else min(vals)
        row = f"{stat_name:<{proj_width}}"
        for i, k in enumerate(col_keys):
            v = stats[k][stat_name]
            is_best = (v == best_val)
            s = format_val(v, is_best, decimals)
            row += f"  {s:>{col_width}}" if i % 2 == 0 else f"{s:>{col_width}}"
        lines.append(row)

    lines.append("-" * total_width)
    return "\n".join(lines)


def build_comparison_table(stm_data, ltm_data, budget, dist_key, metric="fdr"):
    """Build a formatted text table comparing STM vs LTM for a specific distance metric.

    metric: "fdr" (higher is better) or "time" (lower is better)
    dist_key: "cosine" or "euclidean"
    """
    model_map = {
        "codebert": "CodeBERT",
        "graphcodebert": "GraphCodeBERT",
        "unixcoder": "UniXCoder",
        "starencoder": "StarEncoder",
    }
    model_keys = ["codebert", "graphcodebert", "unixcoder", "starencoder"]

    higher_is_better = (metric == "fdr")
    decimals = 2 if metric == "fdr" else 4
    metric_label = "FDR" if metric == "fdr" else "Minimization Time (seconds)"
    best_word = "highest" if higher_is_better else "lowest"
    dist_label = "Cosine" if dist_key == "cosine" else "Euclidean"

    # Merge STM and LTM data into unified structure
    # data[project][(model_key, "stm")] and data[project][(model_key, "ltm")]
    data = {}
    for project in PROJECTS:
        data[project] = {}
        for model_key in model_keys:
            data[project][(model_key, "stm")] = stm_data[project][(model_key, dist_key)]
            data[project][(model_key, "ltm")] = ltm_data[project][(model_key, dist_key)]

    # Column keys for iteration: (model, approach) pairs
    col_keys = []
    for model_key in model_keys:
        col_keys.append((model_key, "stm"))
        col_keys.append((model_key, "ltm"))

    # Compute statistics
    stats = {}
    for key in col_keys:
        values = [data[p][key] for p in PROJECTS]
        arr = np.array(values)
        stats[key] = {
            "Min": np.min(arr),
            "25% Quantile": np.percentile(arr, 25),
            "Mean": np.mean(arr),
            "Median": np.median(arr),
            "75% Quantile": np.percentile(arr, 75),
            "Max": np.max(arr),
        }
    stat_names = ["Min", "25% Quantile", "Mean", "Median", "75% Quantile", "Max"]

    # Determine column widths
    proj_width = max(len("Project"), max(len(p) for p in PROJECTS), len("75% Quantile"), len("Statistics"))
    col_width = max(7, decimals + 4)  # enough for *0.00* or *0.0000*

    # Build output
    lines = []

    # Title
    title = f"TABLE: Results and descriptive statistics of {metric_label} of STM vs LTM across projects"
    title2 = f"for the {budget}% minimization budget using {dist_label} similarity. The {best_word} results are marked with *asterisks*."
    lines.append(title)
    lines.append(title2)
    lines.append("")

    # Header row 1: model names spanning 2 columns each
    header1 = f"{'Project':<{proj_width}}"
    for model_key in model_keys:
        name = model_map[model_key]
        span = col_width * 2
        header1 += f"  {name:^{span}}"
    lines.append(header1)

    # Header row 2: STM LTM for each model
    header2 = f"{'':<{proj_width}}"
    for _ in range(4):
        header2 += f"  {'STM':>{col_width}}{'LTM':>{col_width}}"
    lines.append(header2)

    # Separator
    total_width = proj_width + 2 + (col_width * 2 + 2) * 4
    lines.append("-" * total_width)

    # Project rows
    for project in PROJECTS:
        vals = [data[project][k] for k in col_keys]
        best_val = max(vals) if higher_is_better else min(vals)
        row = f"{project:<{proj_width}}"
        for i, k in enumerate(col_keys):
            v = data[project][k]
            is_best = (v == best_val)
            s = format_val(v, is_best, decimals)
            row += f"  {s:>{col_width}}" if i % 2 == 0 else f"{s:>{col_width}}"
        lines.append(row)

    # Statistics separator
    lines.append("-" * total_width)
    lines.append(f"{'Statistics':<{proj_width}}")

    for stat_name in stat_names:
        vals = [stats[k][stat_name] for k in col_keys]
        best_val = max(vals) if higher_is_better else min(vals)
        row = f"{stat_name:<{proj_width}}"
        for i, k in enumerate(col_keys):
            v = stats[k][stat_name]
            is_best = (v == best_val)
            s = format_val(v, is_best, decimals)
            row += f"  {s:>{col_width}}" if i % 2 == 0 else f"{s:>{col_width}}"
        lines.append(row)

    lines.append("-" * total_width)
    return "\n".join(lines)


def main():
    # Create all output directories
    for d in [OUT_DIR, STM_OUT_DIR, LTM_OUT_DIR, COMPARISON_FDR_DIR, COMPARISON_TIME_DIR]:
        os.makedirs(d, exist_ok=True)

    col_keys = []
    for model_key in ["codebert", "graphcodebert", "unixcoder", "starencoder"]:
        for dist_key in ["cosine", "euclidean"]:
            col_keys.append((model_key, dist_key))

    for budget in BUDGETS:
        # --- Read all data for this budget ---
        stm_fdr_data = read_stm_data(budget, metric="fdr")
        ltm_fdr_data = read_ltm_data(budget, metric="fdr")
        stm_time_data = read_stm_data(budget, metric="time")
        ltm_time_data = read_ltm_data(budget, metric="time")

        # --- STM-only tables (to STM subdir) ---
        stm_fdr_table = build_table(stm_fdr_data, "STM (facility_location)", budget, col_keys, metric="fdr")
        stm_fdr_file = os.path.join(STM_OUT_DIR, f"FDR_facility_location_{budget}_budget.txt")
        with open(stm_fdr_file, "w") as f:
            f.write(stm_fdr_table + "\n")
        print(f"Created: {stm_fdr_file}")

        stm_time_table = build_table(stm_time_data, "STM (facility_location)", budget, col_keys, metric="time")
        stm_time_file = os.path.join(STM_OUT_DIR, f"Time_facility_location_{budget}_budget.txt")
        with open(stm_time_file, "w") as f:
            f.write(stm_time_table + "\n")
        print(f"Created: {stm_time_file}")

        # --- LTM-only tables (to LTM subdir) ---
        ltm_fdr_table = build_table(ltm_fdr_data, "LTM", budget, col_keys, metric="fdr")
        ltm_fdr_file = os.path.join(LTM_OUT_DIR, f"FDR_{budget}_budget.txt")
        with open(ltm_fdr_file, "w") as f:
            f.write(ltm_fdr_table + "\n")
        print(f"Created: {ltm_fdr_file}")

        ltm_time_table = build_table(ltm_time_data, "LTM", budget, col_keys, metric="time")
        ltm_time_file = os.path.join(LTM_OUT_DIR, f"Time_{budget}_budget.txt")
        with open(ltm_time_file, "w") as f:
            f.write(ltm_time_table + "\n")
        print(f"Created: {ltm_time_file}")

        # --- STM vs LTM comparison tables (per distance metric) ---
        for dist_key in ["cosine", "euclidean"]:
            # FDR comparison
            fdr_cmp_table = build_comparison_table(stm_fdr_data, ltm_fdr_data, budget, dist_key, metric="fdr")
            fdr_cmp_file = os.path.join(COMPARISON_FDR_DIR, f"{dist_key}_{budget}_budget.txt")
            with open(fdr_cmp_file, "w") as f:
                f.write(fdr_cmp_table + "\n")
            print(f"Created: {fdr_cmp_file}")

            # Time comparison
            time_cmp_table = build_comparison_table(stm_time_data, ltm_time_data, budget, dist_key, metric="time")
            time_cmp_file = os.path.join(COMPARISON_TIME_DIR, f"{dist_key}_{budget}_budget.txt")
            with open(time_cmp_file, "w") as f:
                f.write(time_cmp_table + "\n")
            print(f"Created: {time_cmp_file}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Bootstrap Confidence Interval Analysis for Submodular Methods vs FAST-log
Compares FALCON, LOGDET, and GRAPHCUT single values against FAST-log distributions
"""

import os
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')

# Create statistics directory if it doesn't exist
os.makedirs("statistics", exist_ok=True)

SUBMODULAR_METHODS = ['FALCON', 'LOGDET', 'GRAPHCUT']
EMBEDDING = 'unixcoder-cosine'
BASELINE = 'FAST-log'


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Calculate Cliff's Delta effect size."""
    n_x, n_y = len(x), len(y)
    dominance = 0
    for x_i in x:
        for y_i in y:
            if x_i > y_i:
                dominance += 1
            elif x_i < y_i:
                dominance -= 1
    delta = dominance / (n_x * n_y)
    return delta


def interpret_cliffs_delta(delta: float) -> str:
    """Interpret Cliff's Delta magnitude."""
    abs_delta = abs(delta)
    if abs_delta < 0.147:
        return "negligible"
    elif abs_delta < 0.33:
        return "small"
    elif abs_delta < 0.474:
        return "medium"
    else:
        return "large"


def bootstrap_ci_and_distribution(data: np.ndarray, n_bootstrap: int = 10000,
                                   alpha: float = 0.05, statistic='median'):
    """
    Calculate bootstrap confidence interval and return the full bootstrap distribution.

    Args:
        data: Original data
        n_bootstrap: Number of bootstrap samples
        alpha: Significance level (0.05 for 95% CI)
        statistic: 'median' or 'mean'

    Returns:
        (lower_bound, upper_bound, bootstrap_distribution)
    """
    np.random.seed(42)  # For reproducibility

    bootstrap_statistics = []
    n = len(data)

    stat_func = np.median if statistic == 'median' else np.mean

    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=n, replace=True)
        bootstrap_statistics.append(stat_func(sample))

    bootstrap_statistics = np.array(bootstrap_statistics)
    lower = np.percentile(bootstrap_statistics, (alpha/2) * 100)
    upper = np.percentile(bootstrap_statistics, (1 - alpha/2) * 100)

    return lower, upper, bootstrap_statistics


def bootstrap_p_value(observed_value: float, bootstrap_distribution: np.ndarray) -> float:
    """
    Compute a two-sided bootstrap p-value: the proportion of bootstrap
    medians at least as extreme as the observed value.
    """
    n = len(bootstrap_distribution)
    # Proportion of bootstrap medians >= observed (right tail)
    p_right = np.sum(bootstrap_distribution >= observed_value) / n
    # Proportion of bootstrap medians <= observed (left tail)
    p_left = np.sum(bootstrap_distribution <= observed_value) / n
    # Two-sided p-value
    p = 2.0 * min(p_right, p_left)
    # Clamp to [1/n, 1] — avoid exact 0
    p = max(p, 1.0 / n)
    return min(p, 1.0)


def load_apfd_data(project: str, method: str, base_dir: str = "output") -> np.ndarray:
    """Load APFD data from TSV file."""
    # Determine subdirectory from method name
    if method.startswith('FALCON'):
        subdir = 'FALCON'
    elif method.startswith('FAST'):
        subdir = 'FAST'
    elif method.startswith('LOGDET'):
        subdir = 'LOGDET'
    elif method.startswith('GRAPHCUT'):
        subdir = 'GRAPHCUT'
    else:
        subdir = method.split('-')[0]

    file_path = Path(base_dir) / project / subdir / f"{method}-bbox.tsv"

    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    df = pd.read_csv(file_path, sep='\t')
    return df['APFD'].values


def holm_bonferroni_correction(p_values: list, alpha: float = 0.05) -> list:
    """
    Apply Holm-Bonferroni step-down correction for multiple comparisons.
    """
    n = len(p_values)
    indexed_p_values = [(p, i) for i, p in enumerate(p_values)]
    indexed_p_values.sort(key=lambda x: x[0])

    significant = [False] * n

    for rank, (p_val, orig_idx) in enumerate(indexed_p_values, start=1):
        adjusted_alpha = alpha / (n - rank + 1)
        if p_val <= adjusted_alpha:
            significant[orig_idx] = True
        else:
            break

    return significant


def discover_variants(project_dir: Path, method_prefix: str) -> list:
    """Discover all variants for a given submodular method in a project."""
    method_dir = project_dir / method_prefix
    variants = []
    if method_dir.exists():
        for file in method_dir.glob(f'{method_prefix}-*-bbox.tsv'):
            method_name = file.stem.replace('-bbox', '')
            variants.append(method_name)
    return sorted(variants)


def analyze_project_bootstrap(project: str, base_dir: str = "output",
                               alpha: float = 0.05, n_bootstrap: int = 10000) -> pd.DataFrame:
    """
    Perform bootstrap CI analysis for a single project.
    Compares FALCON, LOGDET, and GRAPHCUT against FAST-log.
    """
    project_dir = Path(base_dir) / project

    # Load FAST-log data (the baseline with multiple runs)
    try:
        fast_log_data = load_apfd_data(project, BASELINE, base_dir)
    except FileNotFoundError:
        print(f"  WARNING: {BASELINE} data not found for {project}, skipping.")
        return pd.DataFrame()

    # Calculate bootstrap CI for FAST-log median and keep distribution for p-values
    ci_lower, ci_upper, boot_dist = bootstrap_ci_and_distribution(
        fast_log_data, n_bootstrap, alpha, 'median'
    )
    fast_log_median = np.median(fast_log_data)
    fast_log_mean = np.mean(fast_log_data)
    fast_log_std = np.std(fast_log_data)

    print(f"\n{'='*80}")
    print(f"Project: {project}")
    print(f"{'='*80}")
    print(f"Baseline: {BASELINE} (n={len(fast_log_data)} runs)")
    print(f"  Median APFD: {fast_log_median:.4f}")
    print(f"  Mean APFD:   {fast_log_mean:.4f}")
    print(f"  Std:         {fast_log_std:.4f}")
    print(f"  95% Bootstrap CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
    print(f"Bootstrap iterations: {n_bootstrap}")

    results = []

    # Compare each submodular method (unixcoder-cosine only) against FAST-log
    for method_prefix in SUBMODULAR_METHODS:
        variant = f"{method_prefix}-{EMBEDDING}"
        try:
            variant_data = load_apfd_data(project, variant, base_dir)
        except FileNotFoundError:
            print(f"  WARNING: {variant} data not found, skipping.")
            continue

        variant_value = variant_data[0]  # Single deterministic value

        # Check if variant value falls outside FAST-log CI
        outside_ci = variant_value < ci_lower or variant_value > ci_upper

        # Proper bootstrap p-value for Holm-Bonferroni
        p_val = bootstrap_p_value(variant_value, boot_dist)

        # Calculate Cliff's Delta (variant single value vs FAST-log distribution)
        delta = cliffs_delta(variant_data, fast_log_data)
        effect_size_interpretation = interpret_cliffs_delta(delta)

        # Determine comparison direction
        if variant_value > fast_log_median:
            comparison = f"{method_prefix} > {BASELINE}"
            advantage = method_prefix
        elif variant_value < fast_log_median:
            comparison = f"{method_prefix} < {BASELINE}"
            advantage = BASELINE
        else:
            comparison = f"{method_prefix} = {BASELINE}"
            advantage = "Tie"

        # Distance from CI boundary
        if variant_value < ci_lower:
            ci_distance = ci_lower - variant_value
        elif variant_value > ci_upper:
            ci_distance = variant_value - ci_upper
        else:
            ci_distance = 0.0

        results.append({
            'method': method_prefix,
            'variant': variant,
            'variant_value': variant_value,
            'baseline': BASELINE,
            'baseline_median': fast_log_median,
            'baseline_mean': fast_log_mean,
            'baseline_std': fast_log_std,
            'baseline_n': len(fast_log_data),
            'ci_lower_95': ci_lower,
            'ci_upper_95': ci_upper,
            'ci_width': ci_upper - ci_lower,
            'outside_ci': outside_ci,
            'ci_distance': ci_distance,
            'p_value': p_val,
            'cliffs_delta': delta,
            'effect_size': effect_size_interpretation,
            'comparison': comparison,
            'advantage': advantage
        })

    return pd.DataFrame(results)


def format_results_table(df: pd.DataFrame) -> str:
    """Format results as a readable table."""
    output = []

    output.append(f"\n{'Method':<10} {'Variant':<35} {'Value':<7} {'FAST-log':<9} "
                  f"{'95% CI':<22} {'Outside':<8} {'p-value':<10} {'delta':<7} {'Effect':<10}")
    output.append("-" * 130)

    for _, row in df.iterrows():
        variant_short = row['variant'].replace(f"{row['method']}-", '')[:33]

        ci_str = f"[{row['ci_lower_95']:.4f}, {row['ci_upper_95']:.4f}]"
        outside = "YES***" if row['outside_ci'] else "no"

        p_str = f"{row['p_value']:.4f}" if row['p_value'] >= 0.0001 else "<0.0001"

        line = (f"{row['method']:<10} {variant_short:<35} "
                f"{row['variant_value']:.4f}  "
                f"{row['baseline_median']:.4f}    "
                f"{ci_str:<22} "
                f"{outside:<8} "
                f"{p_str:<10} "
                f"{row['cliffs_delta']:>6.3f}  "
                f"{row['effect_size']:<10}")

        output.append(line)

    return '\n'.join(output)


def write_summary_report(all_results: dict, alpha: float, n_bootstrap: int):
    """Write a paper-ready summary report to a .txt file."""
    lines = []

    lines.append("=" * 90)
    lines.append(f"Statistical Significance Analysis: Submodular TCP Methods ({EMBEDDING}) vs FAST-log")
    lines.append("=" * 90)
    lines.append("")
    lines.append("Methodology:")
    lines.append(f"  - Embedding: {EMBEDDING}")
    lines.append(f"  - Baseline: FAST-log ({n_bootstrap} bootstrap resamples of the median)")
    lines.append(f"  - Confidence level: {(1 - alpha) * 100:.0f}%")
    lines.append(f"  - Multiple comparison correction: Holm-Bonferroni (per project)")
    lines.append(f"  - Effect size: Cliff's delta (negligible < 0.147, small < 0.33, medium < 0.474, large >= 0.474)")
    lines.append("")

    # ── Per-project detailed tables ──────────────────────────────────────
    for project, df in sorted(all_results.items()):
        fast_med = df['baseline_median'].iloc[0]
        fast_n = int(df['baseline_n'].iloc[0])
        ci_lo = df['ci_lower_95'].iloc[0]
        ci_hi = df['ci_upper_95'].iloc[0]

        lines.append("-" * 90)
        lines.append(f"Project: {project}")
        lines.append(f"FAST-log baseline: median = {fast_med:.4f}, "
                      f"95% CI = [{ci_lo:.4f}, {ci_hi:.4f}], n = {fast_n}")
        lines.append("-" * 90)
        lines.append("")

        header = (f"  {'Method':<10} {'Embedding':<28} {'APFD':<8} "
                  f"{'p-value':<10} {'Sig.':<6} {'delta':<8} {'Effect':<12} {'Dir.':<6}")
        lines.append(header)
        lines.append("  " + "-" * 86)

        for _, row in df.iterrows():
            embedding = row['variant'].replace(f"{row['method']}-", '')
            p_str = f"{row['p_value']:.4f}" if row['p_value'] >= 0.0001 else "<.0001"
            sig = "yes" if row['significant_corrected'] else "no"
            direction = "+" if row['variant_value'] > fast_med else ("-" if row['variant_value'] < fast_med else "=")

            lines.append(
                f"  {row['method']:<10} {embedding:<28} {row['variant_value']:.4f}   "
                f"{p_str:<10} {sig:<6} {row['cliffs_delta']:>6.3f}  {row['effect_size']:<12} {direction:<6}"
            )

        lines.append("")

        # Per-method mini-summary for this project
        for method in SUBMODULAR_METHODS:
            mdf = df[df['method'] == method]
            if mdf.empty:
                continue
            sig_n = mdf['significant_corrected'].sum()
            adv_n = (mdf['advantage'] == method).sum()
            total = len(mdf)
            lines.append(f"  {method}: {sig_n}/{total} significant, "
                          f"{adv_n}/{total} outperform FAST-log")
        lines.append("")

    # ── Cross-project summary table ──────────────────────────────────────
    lines.append("=" * 90)
    lines.append("Cross-Project Summary")
    lines.append("=" * 90)
    lines.append("")

    projects_sorted = sorted(all_results.keys())

    # Build a summary table: rows = methods, columns = projects
    lines.append(f"  Significant comparisons (Holm-Bonferroni corrected, alpha = {alpha}):")
    lines.append("")

    col_w = 12
    header = f"  {'Method':<10}" + "".join(f"{p:<{col_w}}" for p in projects_sorted) + f"{'Total':<{col_w}}"
    lines.append(header)
    lines.append("  " + "-" * (10 + col_w * (len(projects_sorted) + 1)))

    for method in SUBMODULAR_METHODS:
        cells = []
        grand_sig = 0
        grand_total = 0
        for proj in projects_sorted:
            mdf = all_results[proj][all_results[proj]['method'] == method]
            sig_n = int(mdf['significant_corrected'].sum())
            total = len(mdf)
            grand_sig += sig_n
            grand_total += total
            cells.append(f"{sig_n}/{total}")
        total_str = f"{grand_sig}/{grand_total}"
        lines.append(f"  {method:<10}" + "".join(f"{c:<{col_w}}" for c in cells) + f"{total_str:<{col_w}}")

    lines.append("")
    lines.append(f"  Advantage over FAST-log (method APFD > FAST-log median):")
    lines.append("")

    header = f"  {'Method':<10}" + "".join(f"{p:<{col_w}}" for p in projects_sorted) + f"{'Total':<{col_w}}"
    lines.append(header)
    lines.append("  " + "-" * (10 + col_w * (len(projects_sorted) + 1)))

    for method in SUBMODULAR_METHODS:
        cells = []
        grand_adv = 0
        grand_total = 0
        for proj in projects_sorted:
            mdf = all_results[proj][all_results[proj]['method'] == method]
            adv_n = int((mdf['advantage'] == method).sum())
            total = len(mdf)
            grand_adv += adv_n
            grand_total += total
            cells.append(f"{adv_n}/{total}")
        total_str = f"{grand_adv}/{grand_total}"
        lines.append(f"  {method:<10}" + "".join(f"{c:<{col_w}}" for c in cells) + f"{total_str:<{col_w}}")

    lines.append("")

    # ── Grand totals ─────────────────────────────────────────────────────
    lines.append("=" * 90)
    lines.append("Grand Summary")
    lines.append("=" * 90)
    lines.append("")

    for method in SUBMODULAR_METHODS:
        all_method = pd.concat(
            [df[df['method'] == method] for df in all_results.values()]
        )
        total = len(all_method)
        sig = int(all_method['significant_corrected'].sum())
        adv = int((all_method['advantage'] == method).sum())
        median_delta = all_method['cliffs_delta'].median()
        mean_apfd = all_method['variant_value'].mean()

        lines.append(f"  {method} vs FAST-log:")
        lines.append(f"    Configurations tested:  {total}")
        lines.append(f"    Significant (corrected): {sig}/{total} ({100*sig/total:.1f}%)")
        lines.append(f"    Outperforms FAST-log:    {adv}/{total} ({100*adv/total:.1f}%)")
        lines.append(f"    Median Cliff's delta:    {median_delta:.3f} ({interpret_cliffs_delta(median_delta)})")
        lines.append(f"    Mean APFD:               {mean_apfd:.4f}")
        lines.append("")

    # Overall
    combined = pd.concat(all_results.values())
    fast_mean_apfd = combined['baseline_median'].mean()
    lines.append(f"  FAST-log mean median APFD across projects: {fast_mean_apfd:.4f}")
    lines.append("")

    out_path = "statistics/statistical_summary.txt"
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    print(f"\nPaper-ready summary saved to: {out_path}")


def main():
    """Main function to run bootstrap CI analysis."""
    base_dir = "output"
    alpha = 0.05
    n_bootstrap = 10000

    # Find all projects
    projects = []
    for item in Path(base_dir).iterdir():
        if item.is_dir() and not item.name.startswith('.'):
            projects.append(item.name)

    projects = sorted(projects)

    print("="*80)
    print("BOOTSTRAP CONFIDENCE INTERVAL ANALYSIS")
    print(f"FALCON / LOGDET / GRAPHCUT ({EMBEDDING}) vs FAST-log")
    print("="*80)
    print(f"Embedding: {EMBEDDING}")
    print(f"Baseline: {BASELINE}")
    print(f"Methods under test: {', '.join(SUBMODULAR_METHODS)}")
    print(f"Bootstrap samples: {n_bootstrap}")
    print(f"Significance criterion: method value outside FAST-log 95% CI")
    print(f"Multiple comparison correction: Holm-Bonferroni (per project)")
    print(f"Effect size: Cliff's Delta (delta)")
    print("="*80)

    all_results = {}

    for project in projects:
        try:
            results_df = analyze_project_bootstrap(project, base_dir, alpha, n_bootstrap)

            if results_df.empty:
                continue

            # Apply Holm-Bonferroni correction across all comparisons within this project
            p_values = results_df['p_value'].tolist()
            significant_flags = holm_bonferroni_correction(p_values, alpha)
            results_df['significant_corrected'] = significant_flags

            all_results[project] = results_df

            # Print formatted results
            print(format_results_table(results_df))

            # Summary for this project
            print(f"\n  Summary for {project}:")
            for method in SUBMODULAR_METHODS:
                method_df = results_df[results_df['method'] == method]
                if method_df.empty:
                    continue
                outside_ci = method_df['outside_ci'].sum()
                sig_corrected = method_df['significant_corrected'].sum()
                wins = (method_df['advantage'] == method).sum()
                total = len(method_df)
                print(f"    {method:<10}: Outside CI {outside_ci}/{total}, "
                      f"Significant (corrected) {sig_corrected}/{total}, "
                      f"Advantage {wins}/{total}")

            # Save per-project CSV
            output_file = f"statistics/bootstrap_results_{project}.csv"
            results_df.to_csv(output_file, index=False)
            print(f"\n  Results saved to: {output_file}")

        except Exception as e:
            print(f"\nError processing {project}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # ========================================================================
    # Overall cross-project summary
    # ========================================================================
    print("\n" + "="*80)
    print("CROSS-PROJECT SUMMARY")
    print("="*80)

    # Per-method cross-project aggregation
    for method in SUBMODULAR_METHODS:
        total_comparisons = 0
        total_outside_ci = 0
        total_sig_corrected = 0
        total_method_advantage = 0

        print(f"\n--- {method} vs {BASELINE} ---")
        for project, df in sorted(all_results.items()):
            method_df = df[df['method'] == method]
            if method_df.empty:
                continue
            outside_ci = method_df['outside_ci'].sum()
            sig_corrected = method_df['significant_corrected'].sum()
            method_wins = (method_df['advantage'] == method).sum()
            total = len(method_df)

            total_comparisons += total
            total_outside_ci += outside_ci
            total_sig_corrected += sig_corrected
            total_method_advantage += method_wins

            print(f"  {project:<12}: Outside CI {outside_ci}/{total}, "
                  f"Significant {sig_corrected}/{total}, "
                  f"Advantage {method_wins}/{total}")

        if total_comparisons > 0:
            print(f"  {'TOTAL':<12}: Outside CI {total_outside_ci}/{total_comparisons} "
                  f"({100*total_outside_ci/total_comparisons:.1f}%), "
                  f"Significant {total_sig_corrected}/{total_comparisons} "
                  f"({100*total_sig_corrected/total_comparisons:.1f}%), "
                  f"Advantage {total_method_advantage}/{total_comparisons} "
                  f"({100*total_method_advantage/total_comparisons:.1f}%)")

    # Grand total
    print(f"\n{'='*80}")
    print("GRAND TOTAL (all methods combined)")
    print(f"{'='*80}")

    grand_comparisons = 0
    grand_outside = 0
    grand_sig = 0
    grand_advantage = 0

    for project, df in all_results.items():
        grand_comparisons += len(df)
        grand_outside += df['outside_ci'].sum()
        grand_sig += df['significant_corrected'].sum()
        grand_advantage += (df['advantage'].isin(SUBMODULAR_METHODS)).sum()

    if grand_comparisons > 0:
        print(f"Total comparisons: {grand_comparisons}")
        print(f"Outside CI: {grand_outside}/{grand_comparisons} "
              f"({100*grand_outside/grand_comparisons:.1f}%)")
        print(f"Significant (corrected): {grand_sig}/{grand_comparisons} "
              f"({100*grand_sig/grand_comparisons:.1f}%)")
        print(f"Submodular advantage: {grand_advantage}/{grand_comparisons} "
              f"({100*grand_advantage/grand_comparisons:.1f}%)")

    # Save combined results
    if all_results:
        combined_df = pd.concat(
            [df.assign(project=proj) for proj, df in all_results.items()]
        )
        combined_df.to_csv('statistics/bootstrap_results_all_projects.csv', index=False)
        print(f"\nCombined results saved to: statistics/bootstrap_results_all_projects.csv")

        # Write paper-ready summary
        write_summary_report(all_results, alpha, n_bootstrap)


if __name__ == "__main__":
    main()

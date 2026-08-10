"""
compare_stm_ltm.py
Compare STM (Submodular Test Minimization) vs LTM (Learned Test Minimization).
Both approaches use the same language models and similarity measures.
"""

import os
import sys
import pathlib as pl

import pandas as pd
import numpy as np


def compare_stm_ltm(results_path, rate, submodular_function='facility_location'):
    """
    Compare STM vs LTM results for a given budget rate.

    Args:
        results_path: Path to Results directory
        rate: Budget rate (25, 50, or 75)
        submodular_function: Type of submodular function for STM

    Returns:
        DataFrame with comparison summary
    """
    sim_measures = ['cosine', 'euclidean']
    models = ['codebert', 'graphcodebert', 'unixcoder', 'starencoder']

    re_dict = {}

    # --- Load STM results ---
    for model in models:
        stm_file = pl.Path(
            results_path, 'STM', 'Evaluation', 'Version', submodular_function,
            f'{model}_FDR_and_Exec_Time_Results_{rate}%_budget_{submodular_function}.csv'
        )

        if not os.path.exists(stm_file):
            print(f"Warning: STM file not found: {stm_file}")
            continue

        stm_df = pd.read_csv(stm_file)

        for sim in sim_measures:
            filtered = stm_df[
                (stm_df.similarity_measure == sim) &
                (stm_df.project != 'Closure')
            ].sort_values(['project'])

            projects = list(filtered.groupby('project').fdr.mean().keys())
            re_dict['project'] = projects

            re_dict[f'{rate}-stm-{model}-{sim}-fdr'] = list(
                filtered.groupby('project').fdr.mean().round(2).values
            )
            re_dict[f'{rate}-stm-{model}-{sim}-total-time'] = list(
                (filtered.groupby('project').maximization_time.mean() / 60).round(2).values
            )

    # --- Load LTM results ---
    for model in models:
        ltm_file = pl.Path(
            results_path, 'LTM', 'Evaluation', 'Version',
            f'{model}_FDR_and_Exec_Time_Results_{rate}%_budget.csv'
        )

        if not os.path.exists(ltm_file):
            print(f"Warning: LTM file not found: {ltm_file}")
            continue

        ltm_df = pd.read_csv(ltm_file)

        for sim in sim_measures:
            filtered = ltm_df[
                (ltm_df.similarity_measure == sim) &
                (ltm_df.project != 'Closure')
            ].sort_values(['project'])

            re_dict[f'{rate}-ltm-{model}-{sim}-fdr'] = list(
                filtered.groupby('project').fdr.mean().round(2).values
            )
            re_dict[f'{rate}-ltm-{model}-{sim}-total-time'] = list(
                (filtered.groupby('project').minimization_time.mean() / 60).round(2).values
            )

    # Create DataFrame
    df = pd.DataFrame(re_dict)

    # Add statistics rows
    numeric_cols = [col for col in df.columns if col != 'project']
    stats_rows = []

    for stat_name, stat_func in [
        ('Min', 'min'),
        ('25%', lambda x: x.quantile(0.25)),
        ('Mean', 'mean'),
        ('Median', 'median'),
        ('75%', lambda x: x.quantile(0.75)),
        ('Max', 'max')
    ]:
        stat_row = {'project': stat_name}
        for col in numeric_cols:
            if callable(stat_func):
                val = stat_func(df[col])
            else:
                val = getattr(df[col], stat_func)()
            stat_row[col] = round(val, 2)
        stats_rows.append(stat_row)

    stats_df = pd.DataFrame(stats_rows)
    df = pd.concat([df, stats_df], ignore_index=True)

    # Save results
    output_dir = pl.Path(results_path, 'Summary')
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = pl.Path(output_dir, f'Summary - FDR&MT - Results - STM vs LTM - {rate}% budget.csv')
    df.to_csv(output_file, index=False)

    print(f'Done. STM vs LTM summary saved: {output_file}')
    return df


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python compare_stm_ltm.py <root_path> [submodular_function]")
        sys.exit(1)

    root_path = sys.argv[1]
    submodular_function = sys.argv[2] if len(sys.argv) > 2 else 'facility_location'

    results_path = pl.Path(root_path, 'Results')

    # Run comparison for all budget rates
    for rate in ['25', '50', '75']:
        compare_stm_ltm(results_path, rate, submodular_function)

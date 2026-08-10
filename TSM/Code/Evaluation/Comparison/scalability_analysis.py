#!/usr/bin/env python3
"""
Scalability Analysis: Compare execution time of GA (LTM) vs STM approaches
as test suite size grows.

Creates line plots showing execution time (Y-axis) vs projects ordered by
test suite size (X-axis) for run 1 only.

Separate plots are generated for each budget level (25%, 50%, 75%).
"""

import pathlib as pl
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

# Projects ordered by average number of test methods (ascending)
PROJECT_ORDER = ['JacksonXml', 'JxPath', 'JacksonCore', 'Jsoup', 'Gson', 'Collections', 'Closure']

# Display names for cleaner plot labels
PROJECT_DISPLAY = {
    'JacksonXml': 'JacksonXML',
    'JxPath': 'JxPath',
    'JacksonCore': 'JacksonCore',
    'Jsoup': 'Jsoup',
    'Gson': 'Gson',
    'Collections': 'Collections',
    'Closure': 'Closure'
}


def load_ltm_timing_data(results_path, budget, model, sim_measure, run=1):
    """
    Load execution time data from LTM (GA) results for a specific run.
    Returns a dict of project -> execution time (in seconds).
    """
    ltm_path = pl.Path(results_path, 'LTM', 'Minimization', str(budget), f'run_{run}', model, sim_measure)

    timing_data = {}

    if not ltm_path.exists():
        print(f"Warning: LTM path not found: {ltm_path}")
        return timing_data

    for project_dir in ltm_path.iterdir():
        if project_dir.is_dir():
            project = project_dir.name
            # Look for the timing/results file
            results_file = project_dir / 'minimization_results.csv'
            if results_file.exists():
                df = pd.read_csv(results_file)
                if 'minimization_time' in df.columns:
                    timing_data[project] = df['minimization_time'].iloc[0]
                elif 'execution_time' in df.columns:
                    timing_data[project] = df['execution_time'].iloc[0]

    return timing_data


def load_stm_timing_data(results_path, budget, model, sim_measure, submodular_func, run=1):
    """
    Load execution time data from STM results for a specific run.
    Returns a dict of project -> execution time (in seconds).
    """
    stm_path = pl.Path(results_path, 'STM', 'Maximization', str(budget), f'run_{run}', model, sim_measure, submodular_func)

    timing_data = {}

    if not stm_path.exists():
        print(f"Warning: STM path not found: {stm_path}")
        return timing_data

    for project_dir in stm_path.iterdir():
        if project_dir.is_dir():
            project = project_dir.name
            # Look for the timing/results file
            results_file = project_dir / 'maximization_results.csv'
            if results_file.exists():
                df = pd.read_csv(results_file)
                if 'maximization_time' in df.columns:
                    timing_data[project] = df['maximization_time'].iloc[0]
                elif 'execution_time' in df.columns:
                    timing_data[project] = df['execution_time'].iloc[0]

    return timing_data


def create_scalability_plot(results_path, budget, output_dir, model='codebert', sim_measure='cosine'):
    """
    Create a scalability plot comparing LTM (GA) vs STM execution times.

    Args:
        results_path: Path to Results directory
        budget: Budget percentage (25, 50, or 75)
        output_dir: Directory to save plots
        model: Language model to use
        sim_measure: Similarity measure to use
    """
    # Load timing data for run 1
    ltm_times = load_ltm_timing_data(results_path, budget, model, sim_measure, run=1)
    stm_fl_times = load_stm_timing_data(results_path, budget, model, sim_measure, 'facility_location', run=1)
    stm_ld_times = load_stm_timing_data(results_path, budget, model, sim_measure, 'log_determinant', run=1)

    # Prepare data in project order
    projects = []
    ltm_data = []
    stm_fl_data = []
    stm_ld_data = []

    for project in PROJECT_ORDER:
        if project in ltm_times or project in stm_fl_times or project in stm_ld_times:
            projects.append(PROJECT_DISPLAY.get(project, project))
            ltm_data.append(ltm_times.get(project, np.nan))
            stm_fl_data.append(stm_fl_times.get(project, np.nan))
            stm_ld_data.append(stm_ld_times.get(project, np.nan))

    if not projects:
        print(f"No data found for budget {budget}%")
        return

    # Convert to minutes for better readability
    ltm_data = [t / 60 if not np.isnan(t) else np.nan for t in ltm_data]
    stm_fl_data = [t / 60 if not np.isnan(t) else np.nan for t in stm_fl_data]
    stm_ld_data = [t / 60 if not np.isnan(t) else np.nan for t in stm_ld_data]

    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(projects))

    # Plot lines
    ax.plot(x, ltm_data, 'o-', label='LTM (Genetic Algorithm)', linewidth=2, markersize=8, color='#1f77b4')
    ax.plot(x, stm_fl_data, 's--', label='STM (Facility Location)', linewidth=2, markersize=8, color='#ff7f0e')
    ax.plot(x, stm_ld_data, '^:', label='STM (Log Determinant)', linewidth=2, markersize=8, color='#2ca02c')

    ax.set_xlabel('Projects (ordered by test suite size)', fontsize=12)
    ax.set_ylabel('Execution Time (minutes)', fontsize=12)
    ax.set_title(f'Scalability Comparison - {budget}% Budget\n({model}, {sim_measure})', fontsize=14)

    ax.set_xticks(x)
    ax.set_xticklabels(projects, rotation=45, ha='right')

    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save the plot
    output_file = pl.Path(output_dir, f'scalability_{budget}pct_{model}_{sim_measure}.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_file}")

    return {
        'projects': projects,
        'ltm': ltm_data,
        'stm_fl': stm_fl_data,
        'stm_ld': stm_ld_data
    }


def create_all_scalability_plots(results_path, output_dir):
    """
    Create scalability plots for all budget levels.
    """
    budgets = [25, 50, 75]
    models = ['codebert', 'graphcodebert', 'unixcoder', 'starencoder']
    sim_measures = ['cosine', 'euclidean']

    # Ensure output directory exists
    output_path = pl.Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Create a combined plot for each budget (using default model/sim)
    for budget in budgets:
        print(f"\nProcessing {budget}% budget...")
        create_scalability_plot(results_path, budget, output_path)

    # Optionally create plots for all model/sim combinations
    for budget in budgets:
        for model in models:
            for sim in sim_measures:
                create_scalability_plot(results_path, budget, output_path, model, sim)


def create_summary_scalability_plot(results_path, output_dir):
    """
    Create a summary plot showing all budgets in subplots.
    """
    budgets = [25, 50, 75]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, budget in enumerate(budgets):
        ax = axes[idx]

        # Load timing data for run 1 (using codebert, cosine as default)
        ltm_times = load_ltm_timing_data(results_path, budget, 'codebert', 'cosine', run=1)
        stm_fl_times = load_stm_timing_data(results_path, budget, 'codebert', 'cosine', 'facility_location', run=1)
        stm_ld_times = load_stm_timing_data(results_path, budget, 'codebert', 'cosine', 'log_determinant', run=1)

        # Prepare data in project order
        projects = []
        ltm_data = []
        stm_fl_data = []
        stm_ld_data = []

        for project in PROJECT_ORDER:
            if project in ltm_times or project in stm_fl_times or project in stm_ld_times:
                projects.append(PROJECT_DISPLAY.get(project, project))
                ltm_data.append(ltm_times.get(project, np.nan) / 60)  # Convert to minutes
                stm_fl_data.append(stm_fl_times.get(project, np.nan) / 60)
                stm_ld_data.append(stm_ld_times.get(project, np.nan) / 60)

        if not projects:
            continue

        x = np.arange(len(projects))

        ax.plot(x, ltm_data, 'o-', label='LTM (GA)', linewidth=2, markersize=6, color='#1f77b4')
        ax.plot(x, stm_fl_data, 's--', label='STM (FL)', linewidth=2, markersize=6, color='#ff7f0e')
        ax.plot(x, stm_ld_data, '^:', label='STM (LD)', linewidth=2, markersize=6, color='#2ca02c')

        ax.set_xlabel('Projects', fontsize=10)
        ax.set_ylabel('Time (min)', fontsize=10)
        ax.set_title(f'{budget}% Budget', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(projects, rotation=45, ha='right', fontsize=8)
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Scalability Analysis: LTM vs STM Execution Time', fontsize=14, y=1.02)
    plt.tight_layout()

    output_path = pl.Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    output_file = output_path / 'scalability_summary.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\nSaved summary plot: {output_file}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python3 scalability_analysis.py <results_path> [output_dir]")
        print("Example: python3 scalability_analysis.py /path/to/Results /path/to/output")
        sys.exit(1)

    results_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else pl.Path(results_path, 'Scalability')

    print("=" * 60)
    print("Scalability Analysis: LTM (GA) vs STM")
    print("=" * 60)

    # Create individual plots for each budget
    create_all_scalability_plots(results_path, output_dir)

    # Create summary plot
    create_summary_scalability_plot(results_path, output_dir)

    print("\n" + "=" * 60)
    print("Scalability analysis complete!")
    print("=" * 60)

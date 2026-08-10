"""
plot_fdr_vs_time.py
Generate FDR vs Time plots comparing STM and LTM approaches.
"""

import pathlib as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys


def load_stm_results(results_path, submodular_function='facility_location'):
    """Load all STM evaluation results."""
    models = ['codebert', 'graphcodebert', 'unixcoder', 'starencoder']
    rates = ['25', '50', '75']

    all_data = []

    for rate in rates:
        for model in models:
            stm_file = pl.Path(results_path, 'STM', 'Evaluation', 'Version', submodular_function,
                              f'{model}_FDR_TSR_and_Exec_Time_Results_{rate}%_budget_{submodular_function}.csv')

            if os.path.exists(stm_file):
                df = pd.read_csv(stm_file)
                df['approach'] = 'STM'
                df['budget'] = int(rate)
                df['model'] = model
                # Use maximization_time as the optimization time
                df['optimization_time'] = df['maximization_time']
                all_data.append(df)

    if all_data:
        return pd.concat(all_data, ignore_index=True)
    return pd.DataFrame()


def load_ltm_results(results_path):
    """Load all LTM evaluation results."""
    models = ['codebert', 'graphcodebert', 'unixcoder', 'starencoder']
    rates = ['25', '50', '75']

    all_data = []

    for rate in rates:
        for model in models:
            ltm_file = pl.Path(results_path, 'LTM',
                              f'{model}_FDR_TSR_and_Exec_Time_Results_{rate}%_budget.csv')

            if os.path.exists(ltm_file):
                df = pd.read_csv(ltm_file)
                df['approach'] = 'LTM'
                df['budget'] = int(rate)
                df['model'] = model
                # Use minimization_time as the optimization time
                df['optimization_time'] = df['minimization_time']
                all_data.append(df)

    if all_data:
        return pd.concat(all_data, ignore_index=True)
    return pd.DataFrame()


def plot_fdr_vs_time(results_path, output_path, submodular_function='facility_location'):
    """
    Create FDR vs Time scatter plots comparing STM and LTM.
    """
    # Load data
    stm_data = load_stm_results(results_path, submodular_function)
    ltm_data = load_ltm_results(results_path)

    if stm_data.empty and ltm_data.empty:
        print("No data found for plotting.")
        return

    # Combine data
    combined = pd.concat([stm_data, ltm_data], ignore_index=True)

    # Filter out Closure project if present (often problematic)
    combined = combined[combined['project'] != 'Closure']

    # Create output directory
    os.makedirs(output_path, exist_ok=True)

    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')

    # --- Plot 1: Overall FDR vs Time by Approach ---
    fig, ax = plt.subplots(figsize=(10, 6))

    # Aggregate by approach, model, similarity measure, and budget
    agg_data = combined.groupby(['approach', 'model', 'similarity_measure', 'budget']).agg({
        'fdr': 'mean',
        'optimization_time': 'mean'
    }).reset_index()

    colors = {'STM': '#2ecc71', 'LTM': '#e74c3c'}
    markers = {'STM': 'o', 'LTM': 's'}

    for approach in ['STM', 'LTM']:
        data = agg_data[agg_data['approach'] == approach]
        ax.scatter(data['optimization_time'], data['fdr'],
                   c=colors[approach], marker=markers[approach],
                   s=100, alpha=0.7, label=approach, edgecolors='black', linewidths=0.5)

    ax.set_xlabel('Optimization Time (seconds)', fontsize=12)
    ax.set_ylabel('Fault Detection Rate (FDR)', fontsize=12)
    ax.set_title(f'FDR vs Optimization Time: STM vs LTM\n(Submodular: {submodular_function})', fontsize=14)
    ax.legend(title='Approach', fontsize=10)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(pl.Path(output_path, f'fdr_vs_time_overall_{submodular_function}.png'), dpi=300, bbox_inches='tight')
    plt.savefig(pl.Path(output_path, f'fdr_vs_time_overall_{submodular_function}.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved: fdr_vs_time_overall_{submodular_function}.png/pdf")

    # --- Plot 2: FDR vs Time by Budget Level ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for idx, budget in enumerate([25, 50, 75]):
        ax = axes[idx]
        budget_data = agg_data[agg_data['budget'] == budget]

        for approach in ['STM', 'LTM']:
            data = budget_data[budget_data['approach'] == approach]
            ax.scatter(data['optimization_time'], data['fdr'],
                       c=colors[approach], marker=markers[approach],
                       s=100, alpha=0.7, label=approach, edgecolors='black', linewidths=0.5)

        ax.set_xlabel('Optimization Time (s)', fontsize=11)
        if idx == 0:
            ax.set_ylabel('Fault Detection Rate (FDR)', fontsize=11)
        ax.set_title(f'{budget}% Budget', fontsize=12)
        ax.legend(title='Approach', fontsize=9)
        ax.set_ylim(0, 1.05)

    fig.suptitle(f'FDR vs Optimization Time by Budget Level\n(Submodular: {submodular_function})', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(pl.Path(output_path, f'fdr_vs_time_by_budget_{submodular_function}.png'), dpi=300, bbox_inches='tight')
    plt.savefig(pl.Path(output_path, f'fdr_vs_time_by_budget_{submodular_function}.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved: fdr_vs_time_by_budget_{submodular_function}.png/pdf")

    # --- Plot 3: FDR vs Time by Model ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    models = ['codebert', 'graphcodebert', 'unixcoder', 'starencoder']
    model_names = {'codebert': 'CodeBERT', 'graphcodebert': 'GraphCodeBERT',
                   'unixcoder': 'UniXcoder', 'starencoder': 'StarEncoder'}

    for idx, model in enumerate(models):
        ax = axes[idx]
        model_data = agg_data[agg_data['model'] == model]

        for approach in ['STM', 'LTM']:
            data = model_data[model_data['approach'] == approach]
            ax.scatter(data['optimization_time'], data['fdr'],
                       c=colors[approach], marker=markers[approach],
                       s=100, alpha=0.7, label=approach, edgecolors='black', linewidths=0.5)

        ax.set_xlabel('Optimization Time (s)', fontsize=11)
        ax.set_ylabel('FDR', fontsize=11)
        ax.set_title(model_names.get(model, model), fontsize=12)
        ax.legend(title='Approach', fontsize=9)
        ax.set_ylim(0, 1.05)

    fig.suptitle(f'FDR vs Optimization Time by Language Model\n(Submodular: {submodular_function})', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(pl.Path(output_path, f'fdr_vs_time_by_model_{submodular_function}.png'), dpi=300, bbox_inches='tight')
    plt.savefig(pl.Path(output_path, f'fdr_vs_time_by_model_{submodular_function}.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved: fdr_vs_time_by_model_{submodular_function}.png/pdf")

    # --- Plot 4: Summary Bar Plot - Mean FDR and Time ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    summary = combined.groupby('approach').agg({
        'fdr': 'mean',
        'optimization_time': 'mean'
    }).reset_index()

    # FDR comparison
    ax = axes[0]
    bars = ax.bar(summary['approach'], summary['fdr'], color=[colors['STM'], colors['LTM']],
                  edgecolor='black', linewidth=1.2)
    ax.set_ylabel('Mean FDR', fontsize=12)
    ax.set_title('Fault Detection Rate Comparison', fontsize=12)
    ax.set_ylim(0, 1)
    for bar, val in zip(bars, summary['fdr']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontsize=11)

    # Time comparison
    ax = axes[1]
    bars = ax.bar(summary['approach'], summary['optimization_time'], color=[colors['STM'], colors['LTM']],
                  edgecolor='black', linewidth=1.2)
    ax.set_ylabel('Mean Optimization Time (s)', fontsize=12)
    ax.set_title('Optimization Time Comparison', fontsize=12)
    for bar, val in zip(bars, summary['optimization_time']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{val:.2f}s', ha='center', va='bottom', fontsize=11)

    fig.suptitle(f'STM vs LTM Summary Comparison\n(Submodular: {submodular_function})', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(pl.Path(output_path, f'fdr_time_summary_{submodular_function}.png'), dpi=300, bbox_inches='tight')
    plt.savefig(pl.Path(output_path, f'fdr_time_summary_{submodular_function}.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved: fdr_time_summary_{submodular_function}.png/pdf")

    # --- Plot 5: Efficiency Plot (FDR / Time) ---
    fig, ax = plt.subplots(figsize=(10, 6))

    # Calculate efficiency: FDR per second of optimization time
    agg_data['efficiency'] = agg_data['fdr'] / (agg_data['optimization_time'] + 0.001)  # avoid div by zero

    efficiency_summary = agg_data.groupby(['approach', 'budget'])['efficiency'].mean().reset_index()

    x = np.arange(3)
    width = 0.35

    stm_eff = efficiency_summary[efficiency_summary['approach'] == 'STM']['efficiency'].values
    ltm_eff = efficiency_summary[efficiency_summary['approach'] == 'LTM']['efficiency'].values

    if len(stm_eff) == 3 and len(ltm_eff) == 3:
        bars1 = ax.bar(x - width/2, stm_eff, width, label='STM', color=colors['STM'], edgecolor='black')
        bars2 = ax.bar(x + width/2, ltm_eff, width, label='LTM', color=colors['LTM'], edgecolor='black')

        ax.set_xlabel('Budget Level (%)', fontsize=12)
        ax.set_ylabel('Efficiency (FDR / Time)', fontsize=12)
        ax.set_title(f'Optimization Efficiency: STM vs LTM\n(Higher is better)', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(['25%', '50%', '75%'])
        ax.legend()

        plt.tight_layout()
        plt.savefig(pl.Path(output_path, f'efficiency_comparison_{submodular_function}.png'), dpi=300, bbox_inches='tight')
        plt.savefig(pl.Path(output_path, f'efficiency_comparison_{submodular_function}.pdf'), bbox_inches='tight')
        plt.close()
        print(f"Saved: efficiency_comparison_{submodular_function}.png/pdf")

    print(f"\nAll plots saved to: {output_path}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python3 plot_fdr_vs_time.py <root_path> [submodular_function]")
        print("  root_path: Path to STM_Replication_Package")
        print("  submodular_function: facility_location (default), log_determinant, or graph_cut")
        sys.exit(1)

    root_path = sys.argv[1]
    submodular_function = sys.argv[2] if len(sys.argv) > 2 else 'facility_location'

    results_path = pl.Path(root_path, 'Results')
    output_path = pl.Path(root_path, 'Results', 'Plots', 'Comparison')

    plot_fdr_vs_time(results_path, output_path, submodular_function)

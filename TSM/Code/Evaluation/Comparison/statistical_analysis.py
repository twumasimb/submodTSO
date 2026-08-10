"""
statistical_analysis.py
Comprehensive statistical analysis to compare embedding models and distance metrics.
Includes: Statistical tests, Box plots, Ranking analysis, Pareto front.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
from scipy import stats
from itertools import combinations


class StatisticalAnalyzer:
    """Comprehensive statistical analysis for STM and LTM configurations."""

    EMBEDDING_MODELS = ['codebert', 'graphcodebert', 'unixcoder', 'starencoder']
    DISTANCE_METRICS = ['cosine', 'euclidean']
    APPROACHES = ['stm', 'ltm']

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)

    def load_data(self, budget: int) -> pd.DataFrame:
        """Load STM vs LTM data for a given budget."""
        file_path = self.data_dir / f"Summary - FDR&MT&TSR - Results - STM vs LTM - {budget}% budget.csv"
        df = pd.read_csv(file_path)
        summary_rows = ['Min', 'Mean', 'Median', '25%', '75%', 'Max']
        return df[~df['project'].isin(summary_rows)].copy()

    def get_config_data(self, df: pd.DataFrame, approach: str, model: str,
                        distance: str, budget: int, metric: str) -> pd.Series:
        """Get data for a specific configuration."""
        if metric == 'time':
            col = f"{budget}-{approach}-{model}-{distance}-total-time"
        else:
            col = f"{budget}-{approach}-{model}-{distance}-{metric}"
        return df[col] if col in df.columns else pd.Series(dtype=float)

    def get_all_configs(self, df: pd.DataFrame, budget: int, metric: str) -> Dict[str, pd.Series]:
        """Get data for all configurations."""
        configs = {}
        for approach in self.APPROACHES:
            for model in self.EMBEDDING_MODELS:
                for distance in self.DISTANCE_METRICS:
                    key = f"{approach.upper()}-{model}-{distance}"
                    data = self.get_config_data(df, approach, model, distance, budget, metric)
                    if not data.empty:
                        configs[key] = data
        return configs

    # ==================== STATISTICAL TESTS ====================

    def wilcoxon_test(self, data1: pd.Series, data2: pd.Series) -> Tuple[float, float]:
        """Perform Wilcoxon signed-rank test."""
        try:
            stat, p_value = stats.wilcoxon(data1, data2)
            return stat, p_value
        except:
            return np.nan, np.nan

    def cliffs_delta(self, data1: pd.Series, data2: pd.Series) -> Tuple[float, str]:
        """Calculate Cliff's Delta effect size."""
        n1, n2 = len(data1), len(data2)
        if n1 == 0 or n2 == 0:
            return np.nan, "N/A"

        # Count dominance
        greater = sum(1 for x in data1 for y in data2 if x > y)
        less = sum(1 for x in data1 for y in data2 if x < y)

        delta = (greater - less) / (n1 * n2)

        # Interpret effect size
        abs_delta = abs(delta)
        if abs_delta < 0.147:
            magnitude = "negligible"
        elif abs_delta < 0.33:
            magnitude = "small"
        elif abs_delta < 0.474:
            magnitude = "medium"
        else:
            magnitude = "large"

        return delta, magnitude

    def compare_distance_metrics(self, budget: int, metric: str = 'fdr') -> pd.DataFrame:
        """Compare cosine vs euclidean for each approach-model combination."""
        df = self.load_data(budget)
        results = []

        for approach in self.APPROACHES:
            for model in self.EMBEDDING_MODELS:
                cosine_data = self.get_config_data(df, approach, model, 'cosine', budget, metric)
                euclidean_data = self.get_config_data(df, approach, model, 'euclidean', budget, metric)

                if cosine_data.empty or euclidean_data.empty:
                    continue

                stat, p_value = self.wilcoxon_test(cosine_data, euclidean_data)
                delta, magnitude = self.cliffs_delta(cosine_data, euclidean_data)

                results.append({
                    'Approach': approach.upper(),
                    'Model': model,
                    'Cosine_Median': cosine_data.median(),
                    'Euclidean_Median': euclidean_data.median(),
                    'Wilcoxon_Stat': stat,
                    'P_Value': p_value,
                    'Significant': 'Yes' if p_value < 0.05 else 'No',
                    'Cliffs_Delta': delta,
                    'Effect_Size': magnitude,
                    'Winner': 'Cosine' if delta > 0 else 'Euclidean' if delta < 0 else 'Tie'
                })

        return pd.DataFrame(results)

    def compare_embedding_models(self, budget: int, approach: str,
                                  distance: str, metric: str = 'fdr') -> pd.DataFrame:
        """Compare all embedding models using Friedman test and pairwise Wilcoxon."""
        df = self.load_data(budget)

        # Get data for all models
        model_data = {}
        for model in self.EMBEDDING_MODELS:
            data = self.get_config_data(df, approach, model, distance, budget, metric)
            if not data.empty:
                model_data[model] = data.values

        if len(model_data) < 2:
            return pd.DataFrame()

        # Friedman test
        try:
            stat, p_value = stats.friedmanchisquare(*model_data.values())
            friedman_result = {'Friedman_Stat': stat, 'Friedman_P': p_value}
        except:
            friedman_result = {'Friedman_Stat': np.nan, 'Friedman_P': np.nan}

        # Pairwise comparisons
        pairwise_results = []
        for (m1, d1), (m2, d2) in combinations(model_data.items(), 2):
            stat, p_value = self.wilcoxon_test(pd.Series(d1), pd.Series(d2))
            delta, magnitude = self.cliffs_delta(pd.Series(d1), pd.Series(d2))

            pairwise_results.append({
                'Model_1': m1,
                'Model_2': m2,
                'M1_Median': np.median(d1),
                'M2_Median': np.median(d2),
                'Wilcoxon_P': p_value,
                'Cliffs_Delta': delta,
                'Effect_Size': magnitude
            })

        return pd.DataFrame(pairwise_results), friedman_result

    # ==================== RANKING ANALYSIS ====================

    def compute_rankings(self, budget: int, metric: str = 'fdr') -> pd.DataFrame:
        """Compute rankings for each configuration per project."""
        df = self.load_data(budget)
        configs = self.get_all_configs(df, budget, metric)

        if not configs:
            return pd.DataFrame()

        # Create DataFrame with all configs
        rank_df = pd.DataFrame(configs)
        rank_df['project'] = df['project'].values

        # Rank per project (higher FDR/TSR = better = rank 1)
        rankings = rank_df.drop('project', axis=1).rank(axis=1, ascending=False)
        rankings['project'] = rank_df['project']

        return rankings

    def average_rank_analysis(self, budget: int, metric: str = 'fdr') -> pd.DataFrame:
        """Compute average rank for each configuration."""
        rankings = self.compute_rankings(budget, metric)
        if rankings.empty:
            return pd.DataFrame()

        avg_ranks = rankings.drop('project', axis=1).mean().sort_values()
        std_ranks = rankings.drop('project', axis=1).std()

        result = pd.DataFrame({
            'Configuration': avg_ranks.index,
            'Avg_Rank': avg_ranks.values,
            'Std_Rank': std_ranks[avg_ranks.index].values
        })
        return result

    def win_tie_loss_matrix(self, budget: int, metric: str = 'fdr') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Compute win/tie/loss counts between all configurations."""
        df = self.load_data(budget)
        configs = self.get_all_configs(df, budget, metric)

        config_names = list(configs.keys())
        n = len(config_names)

        wins = pd.DataFrame(0, index=config_names, columns=config_names)
        losses = pd.DataFrame(0, index=config_names, columns=config_names)

        for i, c1 in enumerate(config_names):
            for j, c2 in enumerate(config_names):
                if i != j:
                    win_count = (configs[c1] > configs[c2]).sum()
                    loss_count = (configs[c1] < configs[c2]).sum()
                    wins.loc[c1, c2] = win_count
                    losses.loc[c1, c2] = loss_count

        # Summary: total wins per config
        summary = pd.DataFrame({
            'Configuration': config_names,
            'Total_Wins': wins.sum(axis=1).values,
            'Total_Losses': losses.sum(axis=1).values,
            'Win_Rate': (wins.sum(axis=1) / (wins.sum(axis=1) + losses.sum(axis=1))).values
        }).sort_values('Total_Wins', ascending=False)

        return wins, summary

    def best_config_per_project(self, budget: int, metric: str = 'fdr') -> pd.DataFrame:
        """Find the best configuration for each project."""
        df = self.load_data(budget)
        configs = self.get_all_configs(df, budget, metric)

        config_df = pd.DataFrame(configs)
        config_df['project'] = df['project'].values

        # Find best config per project
        best_configs = config_df.drop('project', axis=1).idxmax(axis=1)
        config_df['Best_Config'] = best_configs

        # Count how often each config is best
        best_counts = best_configs.value_counts()

        return config_df[['project', 'Best_Config']], best_counts

    # ==================== PARETO FRONT ====================

    def compute_pareto_front(self, budget: int, metric: str = 'fdr') -> Tuple[pd.DataFrame, List[str]]:
        """Compute Pareto-optimal configurations (maximize FDR/TSR, minimize time)."""
        df = self.load_data(budget)

        results = []
        for approach in self.APPROACHES:
            for model in self.EMBEDDING_MODELS:
                for distance in self.DISTANCE_METRICS:
                    metric_data = self.get_config_data(df, approach, model, distance, budget, metric)
                    time_data = self.get_config_data(df, approach, model, distance, budget, 'time')

                    if metric_data.empty or time_data.empty:
                        continue

                    results.append({
                        'Config': f"{approach.upper()}-{model}-{distance}",
                        'Metric_Median': metric_data.median(),
                        'Time_Median': time_data.median(),
                        'Metric_Mean': metric_data.mean(),
                        'Time_Mean': time_data.mean()
                    })

        result_df = pd.DataFrame(results)

        # Find Pareto front (maximize metric, minimize time)
        pareto_configs = []
        for i, row in result_df.iterrows():
            is_dominated = False
            for j, other in result_df.iterrows():
                if i != j:
                    # other dominates row if: higher metric AND lower time
                    if (other['Metric_Median'] >= row['Metric_Median'] and
                        other['Time_Median'] <= row['Time_Median'] and
                        (other['Metric_Median'] > row['Metric_Median'] or
                         other['Time_Median'] < row['Time_Median'])):
                        is_dominated = True
                        break
            if not is_dominated:
                pareto_configs.append(row['Config'])

        result_df['Pareto_Optimal'] = result_df['Config'].isin(pareto_configs)

        return result_df, pareto_configs

    def plot_pareto_front(self, budget: int, metric: str = 'fdr',
                          figsize: Tuple[int, int] = (12, 8),
                          save_path: str = None) -> plt.Figure:
        """Plot Pareto front visualization."""
        result_df, pareto_configs = self.compute_pareto_front(budget, metric)
        metric_label = 'FDR' if metric == 'fdr' else 'TSR'

        fig, ax = plt.subplots(figsize=figsize)

        # Color by approach
        colors = {'STM': '#2E86AB', 'LTM': '#F18F01'}
        markers = {'cosine': 'o', 'euclidean': 's'}

        for _, row in result_df.iterrows():
            config = row['Config']
            approach = config.split('-')[0]
            distance = config.split('-')[-1]

            color = colors[approach]
            marker = markers[distance]
            size = 200 if row['Pareto_Optimal'] else 100
            edge = 'red' if row['Pareto_Optimal'] else 'black'
            linewidth = 3 if row['Pareto_Optimal'] else 0.5

            ax.scatter(row['Time_Median'], row['Metric_Median'],
                      c=color, marker=marker, s=size,
                      edgecolors=edge, linewidth=linewidth, alpha=0.7)

            # Label Pareto-optimal points
            if row['Pareto_Optimal']:
                ax.annotate(config, (row['Time_Median'], row['Metric_Median']),
                           fontsize=8, xytext=(5, 5), textcoords='offset points')

        # Create legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#2E86AB',
                   markersize=10, label='STM-cosine'),
            Line2D([0], [0], marker='s', color='w', markerfacecolor='#2E86AB',
                   markersize=10, label='STM-euclidean'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#F18F01',
                   markersize=10, label='LTM-cosine'),
            Line2D([0], [0], marker='s', color='w', markerfacecolor='#F18F01',
                   markersize=10, label='LTM-euclidean'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
                   markersize=12, markeredgecolor='red', markeredgewidth=2,
                   label='Pareto-optimal')
        ]
        ax.legend(handles=legend_elements, loc='best', fontsize=9)

        ax.set_xlabel('Median Execution Time (minutes)', fontsize=12, fontweight='bold')
        ax.set_ylabel(f'Median {metric_label}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")

        return fig

    # ==================== BOX PLOTS ====================

    def plot_boxplots_by_config(self, budget: int, metric: str = 'fdr',
                                 figsize: Tuple[int, int] = (16, 8),
                                 save_path: str = None) -> plt.Figure:
        """Create box plots comparing all configurations."""
        df = self.load_data(budget)
        configs = self.get_all_configs(df, budget, metric)

        if not configs:
            return None

        metric_label = 'FDR' if metric == 'fdr' else 'TSR'

        # Prepare data for boxplot
        plot_data = []
        for config, values in configs.items():
            for v in values:
                plot_data.append({'Configuration': config, metric_label: v})

        plot_df = pd.DataFrame(plot_data)

        # Sort by median
        order = plot_df.groupby('Configuration')[metric_label].median().sort_values(ascending=False).index

        fig, ax = plt.subplots(figsize=figsize)

        # Color by approach
        palette = {}
        for config in order:
            if config.startswith('STM'):
                palette[config] = '#2E86AB' if 'cosine' in config else '#1a5276'
            else:
                palette[config] = '#F18F01' if 'cosine' in config else '#d35400'

        sns.boxplot(data=plot_df, x='Configuration', y=metric_label,
                    order=order, palette=palette, ax=ax)

        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
        ax.set_ylabel(f'{metric_label}', fontsize=12, fontweight='bold')
        ax.set_xlabel('')
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")

        return fig

    def plot_boxplots_by_approach(self, budget: int, metric: str = 'fdr',
                                   figsize: Tuple[int, int] = (14, 6),
                                   save_path: str = None) -> plt.Figure:
        """Create side-by-side box plots for STM vs LTM."""
        df = self.load_data(budget)
        metric_label = 'FDR' if metric == 'fdr' else 'TSR'

        fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)

        for idx, approach in enumerate(['stm', 'ltm']):
            plot_data = []
            for model in self.EMBEDDING_MODELS:
                for distance in self.DISTANCE_METRICS:
                    data = self.get_config_data(df, approach, model, distance, budget, metric)
                    if not data.empty:
                        for v in data:
                            plot_data.append({
                                'Model': model,
                                'Distance': distance,
                                'Config': f"{model}\n({distance})",
                                metric_label: v
                            })

            plot_df = pd.DataFrame(plot_data)

            if plot_df.empty:
                continue

            palette = {'cosine': '#3498db', 'euclidean': '#e74c3c'}

            sns.boxplot(data=plot_df, x='Model', y=metric_label, hue='Distance',
                       palette=palette, ax=axes[idx])

            axes[idx].set_title(f'{approach.upper()}', fontsize=14, fontweight='bold')
            axes[idx].set_xlabel('')
            axes[idx].grid(True, alpha=0.3, axis='y')
            if idx == 0:
                axes[idx].set_ylabel(metric_label, fontsize=12, fontweight='bold')
            else:
                axes[idx].legend_.remove()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")

        return fig

    # ==================== SAVE RESULTS ====================

    def save_all_results(self, output_dir: str, budgets: List[int] = [25, 50, 75],
                         formats: List[str] = ['png', 'pdf']):
        """Run all analyses and save results."""
        output_path = Path(output_dir)

        for budget in budgets:
            print(f"\n{'='*60}")
            print(f"ANALYSIS FOR {budget}% BUDGET")
            print('='*60)

            # Create subdirectories
            (output_path / 'statistical_tests').mkdir(parents=True, exist_ok=True)
            (output_path / 'boxplots').mkdir(parents=True, exist_ok=True)
            (output_path / 'rankings').mkdir(parents=True, exist_ok=True)
            (output_path / 'pareto').mkdir(parents=True, exist_ok=True)

            for metric in ['fdr', 'tsr']:
                metric_label = 'FDR' if metric == 'fdr' else 'TSR'

                # ===== Statistical Tests =====
                print(f"\n--- {metric_label} Statistical Tests ---")

                # Distance metric comparison
                dist_comparison = self.compare_distance_metrics(budget, metric)
                dist_file = output_path / 'statistical_tests' / f'distance_comparison_{metric}_{budget}pct.txt'
                with open(dist_file, 'w') as f:
                    f.write(f"COSINE vs EUCLIDEAN COMPARISON - {metric_label} ({budget}% Budget)\n")
                    f.write("="*80 + "\n\n")
                    f.write(dist_comparison.to_string(index=False))
                    f.write("\n\n")
                    f.write("Interpretation:\n")
                    f.write("- P_Value < 0.05: Statistically significant difference\n")
                    f.write("- Cliff's Delta: negligible (<0.147), small (<0.33), medium (<0.474), large (>=0.474)\n")
                print(f"Saved: {dist_file}")

                # Embedding model comparison
                for approach in self.APPROACHES:
                    for distance in self.DISTANCE_METRICS:
                        pairwise, friedman = self.compare_embedding_models(budget, approach, distance, metric)
                        if not pairwise.empty:
                            model_file = output_path / 'statistical_tests' / f'embedding_comparison_{approach}_{distance}_{metric}_{budget}pct.txt'
                            with open(model_file, 'w') as f:
                                f.write(f"EMBEDDING MODEL COMPARISON - {approach.upper()} {distance} {metric_label} ({budget}% Budget)\n")
                                f.write("="*80 + "\n\n")
                                f.write(f"Friedman Test: Statistic={friedman['Friedman_Stat']:.4f}, P-value={friedman['Friedman_P']:.4f}\n")
                                f.write(f"Significant: {'Yes' if friedman['Friedman_P'] < 0.05 else 'No'}\n\n")
                                f.write("Pairwise Comparisons (Wilcoxon):\n")
                                f.write("-"*80 + "\n")
                                f.write(pairwise.to_string(index=False))

                # ===== Rankings =====
                print(f"\n--- {metric_label} Ranking Analysis ---")

                avg_ranks = self.average_rank_analysis(budget, metric)
                rank_file = output_path / 'rankings' / f'average_ranks_{metric}_{budget}pct.txt'
                with open(rank_file, 'w') as f:
                    f.write(f"AVERAGE RANK ANALYSIS - {metric_label} ({budget}% Budget)\n")
                    f.write("="*80 + "\n")
                    f.write("(Lower rank = better performance)\n\n")
                    f.write(avg_ranks.to_string(index=False))
                print(f"Saved: {rank_file}")

                wins, win_summary = self.win_tie_loss_matrix(budget, metric)
                win_file = output_path / 'rankings' / f'win_loss_summary_{metric}_{budget}pct.txt'
                with open(win_file, 'w') as f:
                    f.write(f"WIN/LOSS SUMMARY - {metric_label} ({budget}% Budget)\n")
                    f.write("="*80 + "\n\n")
                    f.write(win_summary.to_string(index=False))
                print(f"Saved: {win_file}")

                best_per_project, best_counts = self.best_config_per_project(budget, metric)
                best_file = output_path / 'rankings' / f'best_per_project_{metric}_{budget}pct.txt'
                with open(best_file, 'w') as f:
                    f.write(f"BEST CONFIGURATION PER PROJECT - {metric_label} ({budget}% Budget)\n")
                    f.write("="*80 + "\n\n")
                    f.write("Best Config Counts:\n")
                    f.write("-"*40 + "\n")
                    f.write(best_counts.to_string())
                    f.write("\n\n")
                    f.write("Details per Project:\n")
                    f.write("-"*40 + "\n")
                    f.write(best_per_project.to_string(index=False))
                print(f"Saved: {best_file}")

                # ===== Pareto Front =====
                print(f"\n--- {metric_label} Pareto Analysis ---")

                pareto_df, pareto_configs = self.compute_pareto_front(budget, metric)
                pareto_file = output_path / 'pareto' / f'pareto_analysis_{metric}_{budget}pct.txt'
                with open(pareto_file, 'w') as f:
                    f.write(f"PARETO FRONT ANALYSIS - {metric_label} ({budget}% Budget)\n")
                    f.write("="*80 + "\n\n")
                    f.write("Pareto-optimal configurations (not dominated by any other):\n")
                    f.write("-"*40 + "\n")
                    for config in pareto_configs:
                        f.write(f"  * {config}\n")
                    f.write("\n\nAll Configurations:\n")
                    f.write("-"*80 + "\n")
                    f.write(pareto_df.to_string(index=False))
                print(f"Saved: {pareto_file}")

                for fmt in formats:
                    save_path = output_path / 'pareto' / f'pareto_front_{metric}_{budget}pct.{fmt}'
                    fig = self.plot_pareto_front(budget, metric, save_path=str(save_path))
                    plt.close(fig)

                # ===== Box Plots =====
                print(f"\n--- {metric_label} Box Plots ---")

                for fmt in formats:
                    save_path = output_path / 'boxplots' / f'boxplot_all_configs_{metric}_{budget}pct.{fmt}'
                    fig = self.plot_boxplots_by_config(budget, metric, save_path=str(save_path))
                    if fig:
                        plt.close(fig)

                    save_path = output_path / 'boxplots' / f'boxplot_by_approach_{metric}_{budget}pct.{fmt}'
                    fig = self.plot_boxplots_by_approach(budget, metric, save_path=str(save_path))
                    if fig:
                        plt.close(fig)

        print(f"\n{'='*60}")
        print(f"All results saved to {output_path}/")
        print('='*60)


def main():
    import sys

    if len(sys.argv) < 2:
        print("Usage: python statistical_analysis.py <data_dir> [output_dir]")
        return

    data_dir = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else 'statistical_analysis'

    analyzer = StatisticalAnalyzer(data_dir)
    analyzer.save_all_results(output_dir)


if __name__ == '__main__':
    main()

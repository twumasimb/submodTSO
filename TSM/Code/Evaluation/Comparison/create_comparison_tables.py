"""
create_comparison_tables.py
Create comparison tables for STM and LTM across all embedding models and distance metrics.
Format similar to academic paper tables with statistics.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List


class ComparisonTableGenerator:
    """Generate comparison tables for STM and LTM."""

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

    def create_approach_table(self, budget: int, approach: str, metric: str = 'fdr') -> pd.DataFrame:
        """
        Create a table for one approach (STM or LTM) showing all embedding models.

        Columns: Project, then for each model: Cosine, Euclidean
        Rows: Each project + statistics
        """
        df = self.load_data(budget)
        projects = df['project'].tolist()

        # Build table data
        table_data = {'Project': projects}

        for model in self.EMBEDDING_MODELS:
            for distance in self.DISTANCE_METRICS:
                col_name = f"{model.capitalize()}-{distance.capitalize()}"
                data = self.get_config_data(df, approach, model, distance, budget, metric)
                if not data.empty:
                    table_data[col_name] = data.values
                else:
                    table_data[col_name] = [np.nan] * len(projects)

        result_df = pd.DataFrame(table_data)

        # Add statistics rows
        stats_rows = []
        numeric_cols = [c for c in result_df.columns if c != 'Project']

        for stat_name, stat_func in [('Min', 'min'), ('25% Quantile', lambda x: x.quantile(0.25)),
                                      ('Mean', 'mean'), ('Median', 'median'),
                                      ('75% Quantile', lambda x: x.quantile(0.75)), ('Max', 'max')]:
            row = {'Project': stat_name}
            for col in numeric_cols:
                if callable(stat_func):
                    row[col] = stat_func(result_df[col])
                else:
                    row[col] = getattr(result_df[col], stat_func)()
            stats_rows.append(row)

        stats_df = pd.DataFrame(stats_rows)

        # Add separator row
        sep_row = pd.DataFrame([{'Project': '--- Statistics ---'} | {c: '' for c in numeric_cols}])

        final_df = pd.concat([result_df, sep_row, stats_df], ignore_index=True)

        return final_df

    def format_table_txt(self, df: pd.DataFrame, title: str) -> str:
        """Format DataFrame as a text table with proper alignment."""
        lines = []
        lines.append("=" * 120)
        lines.append(title)
        lines.append("=" * 120)
        lines.append("")

        # Create header with model groupings
        models = self.EMBEDDING_MODELS
        header1 = f"{'Project':<18}"
        header2 = f"{'':<18}"

        for model in models:
            header1 += f" | {model.upper():^21}"
            header2 += f" | {'Cosine':^10} {'Euclidean':^10}"

        lines.append(header1)
        lines.append(header2)
        lines.append("-" * len(header2))

        # Data rows
        for _, row in df.iterrows():
            if row['Project'] == '--- Statistics ---':
                lines.append("-" * len(header2))
                continue

            line = f"{str(row['Project']):<18}"
            for model in models:
                cos_col = f"{model.capitalize()}-Cosine"
                euc_col = f"{model.capitalize()}-Euclidean"

                cos_val = row.get(cos_col, np.nan)
                euc_val = row.get(euc_col, np.nan)

                if pd.isna(cos_val) or cos_val == '':
                    cos_str = "    -   "
                else:
                    cos_str = f"{float(cos_val):^10.2f}"

                if pd.isna(euc_val) or euc_val == '':
                    euc_str = "    -   "
                else:
                    euc_str = f"{float(euc_val):^10.2f}"

                line += f" | {cos_str} {euc_str}"

            lines.append(line)

        lines.append("=" * 120)
        lines.append("")

        return "\n".join(lines)

    def create_combined_table(self, budget: int, metric: str = 'fdr') -> str:
        """Create combined table showing both STM and LTM."""
        metric_label = 'FDR' if metric == 'fdr' else 'TSR'

        output = []
        output.append(f"\n{'#' * 120}")
        output.append(f"# COMPARISON TABLE - {metric_label} - {budget}% Budget")
        output.append(f"# Showing results for each embedding model with Cosine and Euclidean distance metrics")
        output.append(f"{'#' * 120}\n")

        for approach in ['stm', 'ltm']:
            df = self.create_approach_table(budget, approach, metric)
            title = f"{approach.upper()} - {metric_label} Results ({budget}% Budget)"
            output.append(self.format_table_txt(df, title))

        return "\n".join(output)

    def create_side_by_side_table(self, budget: int, metric: str = 'fdr') -> str:
        """Create a side-by-side comparison table (STM | LTM for each model-distance combo)."""
        metric_label = 'FDR' if metric == 'fdr' else 'TSR'
        df = self.load_data(budget)
        projects = df['project'].tolist()

        lines = []
        lines.append("=" * 140)
        lines.append(f"SIDE-BY-SIDE COMPARISON: STM vs LTM - {metric_label} ({budget}% Budget)")
        lines.append("For each Embedding-Distance combination, showing STM | LTM values")
        lines.append("Best value (STM or LTM) for each cell is marked with *")
        lines.append("=" * 140)
        lines.append("")

        # Header
        header1 = f"{'Project':<16}"
        header2 = f"{'':<16}"

        for model in self.EMBEDDING_MODELS:
            header1 += f" | {model.upper():^23}"
            header2 += f" | {'Cos(S|L)':^11} {'Euc(S|L)':^11}"

        lines.append(header1)
        lines.append(header2)
        lines.append("-" * 140)

        # Data rows
        for i, project in enumerate(projects):
            line = f"{project:<16}"

            for model in self.EMBEDDING_MODELS:
                for distance in ['cosine', 'euclidean']:
                    stm_data = self.get_config_data(df, 'stm', model, distance, budget, metric)
                    ltm_data = self.get_config_data(df, 'ltm', model, distance, budget, metric)

                    stm_val = stm_data.values[i] if not stm_data.empty and i < len(stm_data) else np.nan
                    ltm_val = ltm_data.values[i] if not ltm_data.empty and i < len(ltm_data) else np.nan

                    # Mark the better one
                    if pd.notna(stm_val) and pd.notna(ltm_val):
                        if stm_val > ltm_val:
                            cell = f"{stm_val:.2f}*|{ltm_val:.2f}"
                        elif ltm_val > stm_val:
                            cell = f"{stm_val:.2f}|{ltm_val:.2f}*"
                        else:
                            cell = f"{stm_val:.2f}|{ltm_val:.2f}"
                    else:
                        cell = "  -  |  -  "

                    line += f" {cell:^11}"
                line += " |"

            lines.append(line)

        # Statistics
        lines.append("-" * 140)
        lines.append("STATISTICS")
        lines.append("-" * 140)

        for stat_name, stat_func in [('Min', np.min), ('25%', lambda x: np.percentile(x, 25)),
                                      ('Mean', np.mean), ('Median', np.median),
                                      ('75%', lambda x: np.percentile(x, 75)), ('Max', np.max)]:
            line = f"{stat_name:<16}"

            for model in self.EMBEDDING_MODELS:
                for distance in ['cosine', 'euclidean']:
                    stm_data = self.get_config_data(df, 'stm', model, distance, budget, metric)
                    ltm_data = self.get_config_data(df, 'ltm', model, distance, budget, metric)

                    stm_stat = stat_func(stm_data) if not stm_data.empty else np.nan
                    ltm_stat = stat_func(ltm_data) if not ltm_data.empty else np.nan

                    if pd.notna(stm_stat) and pd.notna(ltm_stat):
                        cell = f"{stm_stat:.2f}|{ltm_stat:.2f}"
                    else:
                        cell = "  -  |  -  "

                    line += f" {cell:^11}"
                line += " |"

            lines.append(line)

        lines.append("=" * 140)
        lines.append("")
        lines.append("Legend: S = STM, L = LTM, * = better value")
        lines.append("")

        return "\n".join(lines)

    def generate_all_tables(self, output_dir: str, budgets: List[int] = [25, 50, 75]):
        """Generate all comparison tables."""
        output_path = Path(output_dir) / 'comparison_tables'
        output_path.mkdir(parents=True, exist_ok=True)

        for metric in ['fdr', 'tsr']:
            metric_label = 'FDR' if metric == 'fdr' else 'TSR'

            # Create one file per metric with all budgets
            all_tables = []
            all_tables.append(f"{'#' * 140}")
            all_tables.append(f"# {metric_label} COMPARISON TABLES - STM vs LTM")
            all_tables.append(f"# Comparing all embedding models (CodeBERT, GraphCodeBERT, UniXcoder, StarEncoder)")
            all_tables.append(f"# with Cosine and Euclidean distance metrics")
            all_tables.append(f"{'#' * 140}")
            all_tables.append("")

            for budget in budgets:
                print(f"Generating {metric_label} tables for {budget}% budget...")

                # Separate STM and LTM tables
                all_tables.append(self.create_combined_table(budget, metric))

                # Side-by-side comparison
                all_tables.append(self.create_side_by_side_table(budget, metric))

            # Save to file
            output_file = output_path / f'comparison_tables_{metric}.txt'
            with open(output_file, 'w') as f:
                f.write("\n".join(all_tables))
            print(f"Saved: {output_file}")

        print(f"\nAll tables saved to {output_path}/")


def main():
    import sys

    if len(sys.argv) < 2:
        print("Usage: python create_comparison_tables.py <data_dir> [output_dir]")
        return

    data_dir = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else 'statistical_analysis'

    generator = ComparisonTableGenerator(data_dir)
    generator.generate_all_tables(output_dir)


if __name__ == '__main__':
    main()

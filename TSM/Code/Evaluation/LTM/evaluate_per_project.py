import pathlib as pl
import pandas as pd
import sys

def summarize_results_per_project(results_path):
    lm_models = ['codebert', 'graphcodebert', 'unixcoder', 'starencoder']
    sim_measures = ['cosine', 'euclidean']
    min_rates = [25, 50, 75]
    
    root = pl.Path(results_path)

    for min_rate in min_rates:
        output_dir = root / 'Results' / 'LTM' / 'Evaluation' / 'Project' / f'{min_rate}_budget'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Processing {min_rate}% budget wide-format...")

        for sim in sim_measures:
            # This list will hold a dataframe for each model to be joined later
            model_dfs = []

            for model in lm_models:
                file_path = root / 'Results' / 'LTM' / 'Evaluation' / 'Version' / f'{model}_FDR_and_Exec_Time_Results_{min_rate}%_budget.csv'
                
                if not file_path.exists():
                    continue
                    
                df = pd.read_csv(file_path)
                df = df[(df.project != 'Closure') & (df.similarity_measure == sim)].copy()
                
                if df.empty:
                    continue

                # df['total_time_min'] = df['minimization_time'] / 60
                df['total_time'] = df['minimization_time']

                # Step 1: Aggregate by (project, run) to get per-run FDR and avg time
                # FDR_run = sum(fdr) / number_of_versions for that run
                # avg_time_run = mean(time) across all versions for that run
                per_run_stats = df.groupby(['project', 'run']).agg({
                    'fdr': 'mean',  # This gives FDR_run = sum(fdr)/m where m = num versions
                    'total_time': 'mean'  # Average time across versions for this run
                }).reset_index()
                per_run_stats.columns = ['project', 'run', 'fdr_run', 'avg_time_run']

                # Save intermediate per-run data
                intermediate_path = output_dir / f'{model}_{sim}_per_run_stats.csv'
                per_run_stats.round(4).to_csv(intermediate_path, index=False)

                # Step 2: Aggregate by project across all runs to get final statistics
                stats = per_run_stats.groupby('project').agg({
                    'fdr_run': ['mean', 'median', 'std'],
                    'avg_time_run': ['mean', 'std']
                })

                # Rename columns immediately to include the model name
                # Format: fdr_mean_codebert, time_std_codebert, etc.
                new_cols = []
                for metric, stat in [('fdr', 'mean'), ('fdr', 'median'), ('fdr', 'std'),
                                    ('time', 'mean'), ('time', 'std')]:
                    new_cols.append(f'{metric}_{stat}_{model}')

                stats.columns = new_cols
                model_dfs.append(stats)

            if model_dfs:
                # Concatenate all models side-by-side on the 'project' index
                final_wide_df = pd.concat(model_dfs, axis=1).reset_index()

                output_path = output_dir / f'Summary_{sim}_stats.csv'
                final_wide_df.round(4).to_csv(output_path, index=False)
                
    print(f"\nSummaries saved to: {root}/Results/LTM/Evaluation/Project/")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python script.py <results_path>")
    else:
        summarize_results_per_project(sys.argv[1])
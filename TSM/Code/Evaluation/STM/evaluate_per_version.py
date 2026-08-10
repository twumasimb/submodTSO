"""
evaluate_per_version.py
Evaluate STM (Submodular Test Minimization) results per version.
Calculates FDR (Fault Detection Rate), TSR (Test Suite Reduction), and execution time.
"""

import sys
import os
import ast
import csv
import pathlib as pl

import pandas as pd
import numpy as np


def evaluate_stm(path):
    """
    Evaluate STM results for all models, similarity measures, and budget rates.

    Args:
        path: Root path of the replication package
        submodular_function: Type of submodular function (facility_location, log_determinant, graph_cut)
    """
    # Data paths
    faulty_tests_path = pl.Path(path, 'Data', 'faults_tests.csv')
    projects_path = pl.Path(path, 'Data', 'projects.csv')
    time_path = pl.Path(path, 'Data', 'testing_time')

    # Configuration
    min_rates = ['25', '50', '75']
    models = ['codebert', 'graphcodebert', 'unixcoder', 'starencoder']
    sim_measures = ['cosine', 'euclidean']
    submodular_functions = ['facility_location', 'log_determinant', 'graph_cut']

    # Load data
    projects = list(pd.read_csv(projects_path, header=None)[0])
    faults_tests = pd.read_csv(faulty_tests_path)

    for rate in min_rates:
        for model in models:
            for submodular_function in submodular_functions:
                # Path to STM maximization results
                stm_result_path = pl.Path(path, 'Results', 'STM', 'Maximization')

                # Create evaluation output directory
                evaluation_dir = pl.Path(path, 'Results', 'STM', 'Evaluation', 'Version', submodular_function)
                os.makedirs(evaluation_dir, exist_ok=True)

                # Output file
                result_file = pl.Path(
                    evaluation_dir,
                    f'{model}_FDR_and_Exec_Time_Results_{rate}%_budget_{submodular_function}.csv'
                )

                with open(result_file, 'w', newline="") as results_file:
                    writer = csv.writer(results_file)
                    writer.writerow([
                        'project', 'version', 'language_model', 'similarity_measure',
                        'submodular_function', 'run', 'fdr',
                        'maximization_time'
                    ])

                    # STM is deterministic, so only run once
                    for run in range(1, 2):
                        print(f"{rate} {run}")

                        for sim in sim_measures:
                            for project in projects:
                                faults_tests_pro = faults_tests[faults_tests.project == project]
                                stm_result_path_pro = pl.Path(
                                    stm_result_path, str(rate), f'run_{run}',
                                    model, sim, submodular_function, project
                                )

                                if not os.path.exists(stm_result_path_pro):
                                    continue
                                if len(os.listdir(stm_result_path_pro)) == 0:
                                    continue

                                # Get version files
                                versions = [f for f in os.listdir(stm_result_path_pro) if f.endswith('.csv')]
                                versions = sorted(versions, key=lambda x: int(x[:-4]))

                                for ver in versions:
                                    result_path = pl.Path(stm_result_path_pro, ver)
                                    df_stm = pd.read_csv(result_path)

                                    # Get fault order (version number)
                                    fault_order = df_stm.iloc[0, 1]
                                    faulty_tests_list = list(
                                        faults_tests_pro[faults_tests_pro.fault_order == fault_order].test_name
                                    )

                                    # FDR calculation
                                    fdr = 0
                                    selected_tests = str(df_stm.iloc[0, 6])
                                    for test in faulty_tests_list:
                                        if test in selected_tests:
                                            fdr = 1
                                            break

                                    # Preparation time (shared with LTM, not tracked separately)
                                    # pre_time = 0

                                    # Maximization time
                                    max_time = df_stm.iloc[0, 4]

                                    # # TSR calculation (if testing time data is available)
                                    # tsr = 0
                                    # testing_time_file = pl.Path(time_path, project, f'tcs_time_{ver}')

                                    # if os.path.exists(testing_time_file):
                                    #     try:
                                    #         df_time = pd.read_csv(testing_time_file)
                                    #         total_time = df_time.time.sum()
                                    #         time_dict = dict(zip(df_time['test_case'], df_time['time']))

                                    #         selected_list = ast.literal_eval(df_stm['subset'][0])
                                    #         selected_time = sum(
                                    #             float(time_dict.get(tc.lower(), 0))
                                    #             for tc in selected_list
                                    #         )
                                    #         tsr = 1 - selected_time / total_time if total_time > 0 else 0
                                    #     except Exception:
                                    #         tsr = 0

                                    writer.writerow([
                                        project, ver[:-4], model, sim, submodular_function,
                                        str(run), str(fdr), str(max_time)
                                    ])

                                    # writer.writerow([
                                    #     project, ver[:-4], model, sim, submodular_function,
                                    #     str(run), str(fdr), str(pre_time), str(max_time), str(tsr)
                                    # ])


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python evaluate_per_version.py <root_path> [submodular_function]")
        sys.exit(1)

    root_path = sys.argv[1]

    evaluate_stm(root_path)

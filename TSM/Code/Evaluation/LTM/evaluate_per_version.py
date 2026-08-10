import sys
import pandas as pd
import os
import csv
import pathlib as pl

def evaluate_ltm(path, num_runs=10):
    root_path = pl.Path(path)
    faulty_tests_path = root_path / 'Data' / 'faults_tests.csv'
    projects_path = root_path / 'Data' / 'projects.csv'
    ga_base_path = root_path / 'Results' / 'LTM' / 'Minimization'
    
    min_rates = ['25', '50', '75']
    models = ['codebert', 'graphcodebert', 'unixcoder', 'starencoder']
    sim_measures = ['cosine', 'euclidean']
    
    projects = list(pd.read_csv(projects_path, header=None)[0])
    faults_tests = pd.read_csv(faulty_tests_path)

    for rate in min_rates:
        for model in models:
            # We open the file HERE - once per model/rate combination.
            # This prevents the "Run" loop from overwriting the file 10 times.
            output_dir = root_path / 'Results' / 'LTM' / 'Evaluation' / 'Version'
            output_dir.mkdir(parents=True, exist_ok=True) # Ensure directory exists
            
            result_file = output_dir / f'{model}_FDR_and_Exec_Time_Results_{rate}%_budget.csv'
            
            print(f"Generating: {result_file.name}")
            
            with open(result_file, 'w', newline="") as f:
                writer = csv.writer(f)
                writer.writerow(['project', 'version', 'language_model', 'similarity_measure', 'run', 'fdr', 'minimization_time'])

                # Now we loop through the runs inside the open file context
                for run in range(1, num_runs + 1):
                    print(f"  Processing Rate {rate}, Model {model}, Run {run}...")
                    
                    for sim in sim_measures:
                        for project in projects:
                            if project == 'Closure':
                                continue
                            
                            faults_tests_pro = faults_tests[faults_tests.project == project]
                            ga_result_path_pro = ga_base_path / rate / f'run_{run}' / model / sim / project
                            
                            if ga_result_path_pro.exists() and any(ga_result_path_pro.iterdir()):
                                # Get version files and sort them numerically
                                versions = [f.name for f in ga_result_path_pro.glob('*.csv')]
                                versions.sort(key=lambda x: int(x.split('.')[0]))

                                for ver_file in versions:
                                    re_path = ga_result_path_pro / ver_file
                                    df_ga = pd.read_csv(re_path)
                                    
                                    # Logic for FDR
                                    fault_order = df_ga.iloc[0, 1]
                                    faulty_tests_list = list(faults_tests_pro[faults_tests_pro.fault_order == fault_order].test_name)
                                    
                                    fdr = 0
                                    # Assuming column 6 contains the selected test cases string/list
                                    selected_tests = df_ga.iloc[0, 6]
                                    for test in faulty_tests_list:
                                        if test in selected_tests:
                                            fdr = 1
                                            break
                                    
                                    # Minimization time from column index 4
                                    min_time = df_ga.iloc[0, 4]
                                    
                                    # Write the row (ver_file[:-4] removes '.csv')
                                    writer.writerow([project, ver_file[:-4], model, sim, run, fdr, min_time])

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python script.py <path_to_data> [num_runs]")
    else:
        num_runs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        evaluate_ltm(sys.argv[1], num_runs)
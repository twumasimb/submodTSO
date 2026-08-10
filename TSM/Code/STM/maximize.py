"""
maximize.py
STM (Submodular Test Minimization) - Maximization using submodular functions.
Supports reading similarity matrices from .npy files.
"""

import os
import sys
import time
import numpy as np
import csv
import json
import pathlib as pl

from submodular_functions import FacilityLocation, LogDeterminant, GraphCut


def load_similarity_matrix(sim_path: str, project: str, version: str) -> tuple:
    """
    Load similarity matrix from .npy file.

    Returns:
        Tuple of (similarity_matrix, test_cases)
    """
    npy_path = pl.Path(sim_path) / project / f"{version}.npy"
    json_path = pl.Path(sim_path) / project / f"{version}.json"

    if npy_path.exists():
        similarity_matrix = np.load(str(npy_path))

        # Load test case names from metadata
        if json_path.exists():
            with open(json_path, 'r') as f:
                metadata = json.load(f)
                test_cases = metadata.get('test_cases', [])
        else:
            # Generate default names if metadata not found
            test_cases = [f"test_{i}" for i in range(similarity_matrix.shape[0])]

        return similarity_matrix, test_cases
    else:
        raise FileNotFoundError(f"Similarity matrix not found: {npy_path}")


def MaximizationSubmodular(
    sim_input_path: str,
    search_output_path: str,
    project: str,
    sim_measure: str,
    min_rate: str,
    run: str,
    version: str,
    submodular_function: str = 'facility_location'
):
    """Run submodular maximization for test suite minimization."""

    print(f"  Min Rate: {min_rate}, Run: {run}, Version: {version}, Function: {submodular_function}")

    if os.path.isfile(search_output_path):
        print("    >> Already exists.")
        return

    # Load similarity matrix
    try:
        sim_matrix, L = load_similarity_matrix(sim_input_path, project, version)
    except FileNotFoundError as e:
        print(f"    >> Error: {e}")
        return

    start = time.time()

    # The similarity matrix is already normalized when saved
    # Just ensure it's symmetric and has 1s on diagonal
    norm_sim_matrix = (sim_matrix + sim_matrix.T) / 2
    np.fill_diagonal(norm_sim_matrix, 1.0)

    n_max = round(len(L) * int(min_rate) / 100)

    # Initialize the appropriate submodular function
    if submodular_function == 'facility_location':
        optimizer = FacilityLocation(similarity_matrix=norm_sim_matrix, metric=sim_measure)
    elif submodular_function == 'log_determinant':
        optimizer = LogDeterminant(similarity_matrix=norm_sim_matrix, metric=sim_measure, lambda_param=1)
    elif submodular_function == 'graph_cut':
        optimizer = GraphCut(similarity_matrix=norm_sim_matrix, metric=sim_measure)
    else:
        raise ValueError(f"Unknown submodular function: {submodular_function}")

    # Run lazy greedy optimization
    subset_indices, gain_values = optimizer.lazy_greedy(n_max)

    # Calculate final function value
    function_value = optimizer.evaluate(subset_indices)

    end = time.time()
    elapsed = end - start

    # Convert indices back to test case names
    subset_names = [L[i] for i in subset_indices]

    # Write results
    with open(search_output_path, 'w', newline='') as results_file:
        writer = csv.writer(results_file)
        writer.writerow(['project', 'version', 'sim_measure', 'min_rate', 'time', 'function_value', 'subset'])
        writer.writerow([project, version, sim_measure, min_rate, elapsed, function_value, subset_names])

    print("    >> Done.")


if __name__ == '__main__':
    if len(sys.argv) < 8:
        print("Usage: python maximize.py <sim_input_path> <output_path> <project> <model_name> <sim_measure> <min_rate> <run> [submodular_function]")
        sys.exit(1)

    script = sys.argv[0]
    sim_input_path = sys.argv[1]
    output_path = sys.argv[2]
    project = sys.argv[3]
    model_name = sys.argv[4]
    sim_measure = sys.argv[5]
    min_rate = sys.argv[6]
    run = sys.argv[7]

    # Optional: submodular function type (default: facility_location)
    submodular_function = sys.argv[8] if len(sys.argv) > 8 else 'facility_location'

    # Get all versions for this project
    project_path = pl.Path(sim_input_path) / project
    if not project_path.exists():
        print(f"Error: Project path not found: {project_path}")
        sys.exit(1)

    versions = [f.stem for f in project_path.glob("*.npy")]
    versions = sorted(versions, key=lambda x: int(x) if x.isdigit() else 0)

    print(f"Project: {project}, Versions: {len(versions)}")

    for ver in versions:
        search_output_path = pl.Path(output_path) / f"{ver}.csv"
        MaximizationSubmodular(
            sim_input_path,
            str(search_output_path),
            project,
            sim_measure,
            min_rate,
            run,
            ver,
            submodular_function
        )

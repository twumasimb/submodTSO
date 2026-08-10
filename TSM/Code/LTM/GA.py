"""
GA.py
LTM (Learning-based Test Minimization) - Genetic Algorithm approach.
Supports reading similarity matrices from .npy files.
"""

import os
import sys
import time
import numpy as np
import csv
import json
import pathlib as pl
from scipy.sparse import csr_matrix

# Genetic Algorithm (pymoo 0.6+ compatible)
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize
from pymoo.core.problem import Problem
from pymoo.core.crossover import Crossover
from pymoo.core.sampling import Sampling
from pymoo.core.mutation import Mutation
from pymoo.termination.default import DefaultSingleObjectiveTermination


class InitialSampling(Sampling):
    def _do(self, problem, n_samples, **kwargs):
        X = np.full((n_samples, problem.n_var), False, dtype=bool)

        for k in range(n_samples):
            I = np.random.permutation(problem.n_var)[:problem.n_max]
            X[k, I] = True

        return X


class SubsetProblem(Problem):
    def __init__(self, L, n_max, sim_matrix):
        super().__init__(n_var=len(L), n_obj=1, n_constr=1)
        self.L = L
        self.n_max = n_max
        self.sim_matrix = sim_matrix

    def _evaluate(self, x, out, *args, **kwargs):
        indexes = np.array([np.where(idx) for idx in x])

        out["F"] = np.zeros(x.shape[0])

        for i, idx in enumerate(indexes):
            f_matrix = self.sim_matrix[np.ix_(idx[0], idx[0])]
            out["F"][i] = np.maximum(
                np.max(f_matrix.power(2), axis=0).toarray(),
                np.max(f_matrix.power(2), axis=1).reshape(1, self.n_max).toarray()
            ).sum() / self.n_max

        out["G"] = (self.n_max - np.sum(x, axis=1)) ** 2


class BinaryCrossover(Crossover):
    def __init__(self):
        super().__init__(2, 1, prob=0.9)

    def _do(self, problem, X, **kwargs):
        n_parents, n_matings, n_var = X.shape

        _X = np.full((self.n_offsprings, n_matings, problem.n_var), False)

        for k in range(n_matings):
            p1, p2 = X[0, k], X[1, k]

            both_are_true = np.logical_and(p1, p2)
            _X[0, k, both_are_true] = True

            n_remaining = problem.n_max - np.sum(both_are_true)

            I = np.where(np.logical_xor(p1, p2))[0]

            S = I[np.random.permutation(len(I))][:n_remaining]
            _X[0, k, S] = True

        return _X


class BinaryMutation(Mutation):
    """Custom mutation for binary subset selection that maintains subset size."""
    def __init__(self, prob=0.01):
        super().__init__()
        self.prob = prob

    def _do(self, problem, X, **kwargs):
        for i in range(len(X)):
            if np.random.random() < self.prob:
                # Swap: turn off one True, turn on one False
                true_indices = np.where(X[i])[0]
                false_indices = np.where(~X[i])[0]

                if len(true_indices) > 0 and len(false_indices) > 0:
                    off_idx = np.random.choice(true_indices)
                    on_idx = np.random.choice(false_indices)
                    X[i, off_idx] = False
                    X[i, on_idx] = True
        return X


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


def MinimizationGA(
    sim_input_path: str,
    search_output_path: str,
    project: str,
    sim_measure: str,
    min_rate: str,
    run: str,
    version: str
):
    """Run genetic algorithm minimization."""

    print(f"  Min Rate: {min_rate}, Run: {run}, Version: {version}")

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
    # Convert to upper triangular sparse matrix for GA
    norm_sim_matrix = np.triu(sim_matrix, k=0)
    np.fill_diagonal(norm_sim_matrix, 0)
    sparse_norm_sim_matrix = csr_matrix(norm_sim_matrix)

    n_max = round(len(L) * int(min_rate) / 100)

    problem = SubsetProblem(
        L=L,
        n_max=n_max,
        sim_matrix=sparse_norm_sim_matrix
    )

    algorithm = GA(
        pop_size=100,
        sampling=InitialSampling(),
        crossover=BinaryCrossover(),
        mutation=BinaryMutation(prob=0.01),
        eliminate_duplicates=True
    )

    termination = DefaultSingleObjectiveTermination(
        ftol=0.0025,
        period=30,
        n_max_gen=1000
    )

    result = minimize(
        problem,
        algorithm,
        termination,
        seed=int(run),
        verbose=False
    )

    end = time.time()
    elapsed = end - start

    # Write results
    with open(search_output_path, 'w', newline='') as results_file:
        writer = csv.writer(results_file)
        writer.writerow(['project', 'version', 'sim_measure', 'min_rate', 'time', 'function_value', 'subset'])
        writer.writerow([project, version, sim_measure, min_rate, elapsed, result.F[0], list(np.array(L)[result.X])])

    print("    >> Done.")


if __name__ == '__main__':
    if len(sys.argv) < 8:
        print("Usage: python GA.py <sim_input_path> <output_path> <project> <model_name> <sim_measure> <min_rate> <run>")
        sys.exit(1)

    script = sys.argv[0]
    sim_input_path = sys.argv[1]
    output_path = sys.argv[2]
    project = sys.argv[3]
    model_name = sys.argv[4]
    sim_measure = sys.argv[5]
    min_rate = sys.argv[6]
    run = sys.argv[7]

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
        MinimizationGA(
            sim_input_path,
            str(search_output_path),
            project,
            sim_measure,
            min_rate,
            run,
            ver
        )

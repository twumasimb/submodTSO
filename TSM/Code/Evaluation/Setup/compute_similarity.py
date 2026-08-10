"""
compute_similarity.py
Unified similarity matrix computation script for STM and LTM approaches.
Uses sklearn for accurate similarity computation and saves matrices as .npy files.
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances


def load_embeddings(embeddings_path: Path) -> Tuple[np.ndarray, list]:
    """Load embeddings from pickle file and return as numpy array with test case names."""
    with open(embeddings_path, 'rb') as f:
        data = pickle.load(f)

    # Handle different formats
    if isinstance(data, dict):
        # Format: {'test_cases': [...], 'embeddings': np.ndarray}
        test_cases = data['test_cases']
        embeddings = data['embeddings']
        if not isinstance(embeddings, np.ndarray):
            embeddings = np.array(embeddings)
    elif isinstance(data, pd.DataFrame):
        # Format: DataFrame with 'test_case' and 'embedding' columns
        test_cases = data['test_case'].tolist()
        embeddings = np.vstack(data['embedding'].values)
    else:
        raise ValueError(f"Unknown embedding format: {type(data)}")

    return embeddings, test_cases


def compute_similarity_matrix(
    embeddings: np.ndarray,
    metric: str = 'cosine'
) -> np.ndarray:
    """
    Compute similarity matrix using sklearn.

    Args:
        embeddings: numpy array of shape (n_samples, n_features)
        metric: 'cosine' or 'euclidean'

    Returns:
        Similarity matrix of shape (n_samples, n_samples)
    """
    if metric == 'cosine':
        # Cosine similarity is already in [-1, 1] range
        # For normalized vectors, it's in [0, 1]
        similarity = cosine_similarity(embeddings)
    elif metric == 'euclidean':
        # Convert Euclidean distance to similarity
        # Using 1/(1+d) transformation to get values in (0, 1]
        distances = euclidean_distances(embeddings)
        similarity = 1.0 / (1.0 + distances)
    else:
        raise ValueError(f"Unknown metric: {metric}. Use 'cosine' or 'euclidean'")

    # Ensure symmetric matrix (handle numerical precision issues)
    similarity = (similarity + similarity.T) / 2

    # Set diagonal to 1 (self-similarity)
    np.fill_diagonal(similarity, 1.0)

    return similarity


def save_similarity_matrix(
    similarity_matrix: np.ndarray,
    test_cases: list,
    output_path: Path,
    format: str = 'npy'
):
    """
    Save similarity matrix to file.

    Args:
        similarity_matrix: numpy array of shape (n_samples, n_samples)
        test_cases: list of test case names (for metadata)
        output_path: path to save the file
        format: 'npy' (numpy binary) or 'npz' (compressed numpy)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if format == 'npy':
        np.save(output_path, similarity_matrix)
        # Save metadata (test case names) separately
        metadata_path = output_path.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump({'test_cases': test_cases}, f)
    elif format == 'npz':
        np.savez_compressed(
            output_path,
            similarity_matrix=similarity_matrix,
            test_cases=test_cases
        )
    else:
        raise ValueError(f"Unknown format: {format}. Use 'npy' or 'npz'")


def load_similarity_matrix(file_path: Path) -> Tuple[np.ndarray, list]:
    """
    Load similarity matrix from file.

    Returns:
        Tuple of (similarity_matrix, test_cases)
    """
    if file_path.suffix == '.npy':
        similarity_matrix = np.load(file_path)
        metadata_path = file_path.with_suffix('.json')
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                test_cases = metadata.get('test_cases', [])
        else:
            test_cases = []
    elif file_path.suffix == '.npz':
        data = np.load(file_path, allow_pickle=True)
        similarity_matrix = data['similarity_matrix']
        test_cases = data['test_cases'].tolist() if 'test_cases' in data else []
    else:
        raise ValueError(f"Unknown file format: {file_path.suffix}")

    return similarity_matrix, test_cases


def process_version(
    embeddings_path: Path,
    output_base_path: Path,
    project: str,
    version: str,
    model_name: str,
    metrics: list = ['cosine', 'euclidean']
) -> Dict:
    """Process a single version: load embeddings and compute similarity matrices."""

    results = {'project': project, 'version': version, 'model': model_name}

    # Load embeddings
    embeddings, test_cases = load_embeddings(embeddings_path)
    results['n_test_cases'] = len(test_cases)

    # Compute and save similarity matrices for each metric
    for metric in metrics:
        output_path = output_base_path / metric.capitalize() / model_name / project / f"{version}.npy"

        if output_path.exists():
            print(f"      {metric}: already exists, skipping")
            continue

        print(f"      Computing {metric} similarity...")
        similarity_matrix = compute_similarity_matrix(embeddings, metric)

        save_similarity_matrix(similarity_matrix, test_cases, output_path)
        print(f"      Saved to {output_path}")

        results[f'{metric}_computed'] = True

    return results


def main():
    if len(sys.argv) < 4:
        print("Usage: python compute_similarity.py <embeddings_path> <output_path> <model_name> [project]")
        print("       embeddings_path: path to directory containing TestMethods_<model>_embeddings/")
        print("       output_path: path to Data/Similarity directory")
        print("       model_name: name of the embedding model (e.g., codebert, unixcoder)")
        print("       project: optional, specific project to process (default: all)")
        sys.exit(1)

    embeddings_base_path = Path(sys.argv[1])
    output_base_path = Path(sys.argv[2])
    model_name = sys.argv[3]
    specific_project = sys.argv[4] if len(sys.argv) > 4 else None

    embeddings_dir = embeddings_base_path / f"TestMethods_{model_name}_embeddings"

    if not embeddings_dir.exists():
        print(f"Error: Embeddings directory not found: {embeddings_dir}")
        sys.exit(1)

    # Get projects to process
    if specific_project:
        projects = [specific_project]
    else:
        projects = [d for d in os.listdir(embeddings_dir) if (embeddings_dir / d).is_dir()]

    print(f"Processing {len(projects)} projects for model: {model_name}")
    print(f"Output: {output_base_path}")

    all_results = []

    for project in sorted(projects):
        print(f"\nProject: {project}")
        project_embeddings_dir = embeddings_dir / project

        if not project_embeddings_dir.is_dir():
            print(f"  Skipping: not a directory")
            continue

        # Get all versions
        versions = [f.stem for f in project_embeddings_dir.glob("*.pkl")]
        versions = sorted(versions, key=lambda x: int(x) if x.isdigit() else 0)

        for version in versions:
            print(f"  Version {version}:")
            embeddings_path = project_embeddings_dir / f"{version}.pkl"

            try:
                result = process_version(
                    embeddings_path,
                    output_base_path,
                    project,
                    version,
                    model_name
                )
                all_results.append(result)
            except Exception as e:
                print(f"    Error: {e}")

    # Save processing summary
    if all_results:
        summary_df = pd.DataFrame(all_results)
        summary_path = output_base_path / f"similarity_computation_{model_name}_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"\nSummary saved to {summary_path}")

    print("\nDone.")


if __name__ == '__main__':
    main()
#!/bin/bash
# minimize.sh
# Run LTM (Learning-based Test Minimization) using Genetic Algorithm

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Paths
DATA_DIR="$ROOT_DIR/Data"
RESULTS_DIR="$ROOT_DIR/Results/LTM"
SIMILARITY_PATH="$DATA_DIR/Similarity"

echo "========================================"
echo "LTM Minimization (Genetic Algorithm)"
echo "========================================"
echo "Similarity path: $SIMILARITY_PATH"
echo "Results path: $RESULTS_DIR"
echo "========================================"

for budget in 25 50 75; do
    echo "Budget: $budget%"
    for run in {1..10}; do
        echo "  Run: $run"
        for model_name in "codebert" "graphcodebert" "unixcoder" "starencoder"; do
            echo "    Language model: $model_name"
            for sim in "cosine" "euclidean"; do
                sim_path="$SIMILARITY_PATH/${sim^}/$model_name"  # Capitalize first letter

                if [ ! -d "$sim_path" ]; then
                    echo "      Warning: $sim_path not found, skipping..."
                    continue
                fi

                for project in $(ls "$sim_path" 2>/dev/null); do
                    if [ "$project" = "Closure" ]; then
                        continue
                    fi
                    echo "      Project: $project, Similarity: $sim"
                    output_path="$RESULTS_DIR/Minimization/$budget/run_$run/$model_name/$sim/$project"
                    mkdir -p "$output_path"

                    python3 "$SCRIPT_DIR/GA.py" \
                        "$sim_path" \
                        "$output_path" \
                        "$project" \
                        "$model_name" \
                        "$sim" \
                        "$budget" \
                        "$run"
                done
            done
        done
    done
done

echo "========================================"
echo "LTM Minimization complete!"
echo "========================================"

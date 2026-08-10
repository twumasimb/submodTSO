#!/bin/bash
# maximize.sh
# Run STM (Submodular Test Minimization) maximization

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Paths
DATA_DIR="$ROOT_DIR/Data"
RESULTS_DIR="$ROOT_DIR/Results/STM"
SIMILARITY_PATH="$DATA_DIR/Similarity"

# Submodular function to use (facility_location, log_determinant, or graph_cut)
SUBMODULAR_FUNCTION="${SUBMODULAR_FUNCTION:-graph_cut}"

echo "========================================"
echo "STM Maximization"
echo "========================================"
echo "Similarity path: $SIMILARITY_PATH"
echo "Results path: $RESULTS_DIR"
echo "Submodular function: $SUBMODULAR_FUNCTION"
echo "========================================"

for budget in 25 50 75; do
    echo "Budget: $budget%"
    for run in 1; do
        echo "  Run: $run"
        for model_name in "unixcoder" "codebert" "graphcodebert" "starencoder"; do
        # for model_name in "unixcoder" ; do
            echo "    Language model: $model_name"
            for sim in "cosine" "euclidean"; do
            # for sim in "cosine"; do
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
                    output_path="$RESULTS_DIR/Maximization/$budget/run_$run/$model_name/$sim/$SUBMODULAR_FUNCTION/$project"
                    mkdir -p "$output_path"

                    python3 "$SCRIPT_DIR/maximize.py" \
                        "$sim_path" \
                        "$output_path" \
                        "$project" \
                        "$model_name" \
                        "$sim" \
                        "$budget" \
                        "$run" \
                        "$SUBMODULAR_FUNCTION"
                done
            done
        done
    done
done

echo "========================================"
echo "STM Maximization complete!"
echo "========================================"

#!/bin/bash
# setup.sh
# Unified setup script for generating embeddings and computing similarity matrices.
# Skips embedding generation if embeddings already exist.

set -e

# Get script directory for relative paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

# Paths
DATA_DIR="$ROOT_DIR/Data"
TEST_METHODS_PATH="$DATA_DIR/TestMethods"
EMBEDDINGS_PATH="$DATA_DIR/Embeddings"
SIMILARITY_PATH="$DATA_DIR/Similarity"

# Configuration
MODELS=("codebert" "graphcodebert" "unixcoder" "starencoder")
DEVICE="${DEVICE:-cuda}"  # Use DEVICE env var or default to cuda

echo "========================================"
echo "STM/LTM Setup Pipeline"
echo "========================================"
echo "Root directory: $ROOT_DIR"
echo "Test methods: $TEST_METHODS_PATH"
echo "Embeddings: $EMBEDDINGS_PATH"
echo "Similarity: $SIMILARITY_PATH"
echo "Device: $DEVICE"
echo "========================================"

# Step 1: Generate embeddings (skip if exists)
echo ""
echo "Step 1: Generating embeddings"
echo "----------------------------------------"

for model in "${MODELS[@]}"; do
    embeddings_dir="$EMBEDDINGS_PATH/TestMethods_${model}_embeddings"

    if [ -d "$embeddings_dir" ] && [ "$(ls -A "$embeddings_dir" 2>/dev/null)" ]; then
        echo "[$model] Embeddings already exist at $embeddings_dir, skipping..."
    else
        echo "[$model] Generating embeddings..."
        python3 "$SCRIPT_DIR/generate_embeddings.py" \
            "$TEST_METHODS_PATH" \
            "$EMBEDDINGS_PATH" \
            "all" \
            "$model" \
            "$DEVICE"
    fi
done

# Step 2: Compute similarity matrices
echo ""
echo "Step 2: Computing similarity matrices"
echo "----------------------------------------"

for model in "${MODELS[@]}"; do
    echo "[$model] Computing similarity matrices..."
    python3 "$SCRIPT_DIR/compute_similarity.py" \
        "$EMBEDDINGS_PATH" \
        "$SIMILARITY_PATH" \
        "$model"
done

echo ""
echo "========================================"
echo "Setup complete!"
echo "========================================"
echo "Embeddings saved to: $EMBEDDINGS_PATH"
echo "Similarity matrices saved to: $SIMILARITY_PATH"

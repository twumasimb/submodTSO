#!/bin/bash
# evaluate.sh
# Unified evaluation script for STM and LTM approaches.
# Runs evaluation for both methods and generates comparison results.

set -e

# Get script directory for relative paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Parse arguments
APPROACH="${1:-stm}"  # stm, ltm, or both
SUBMODULAR_FUNCTION="${2:-graph_cut}"  # for STM: facility_location, log_determinant, graph_cut
LTM_NUM_RUNS="${3:-10}"  # for LTM: number of runs to evaluate (1 to 10, default: 10)

usage() {
    echo "Usage: $0 [approach] [submodular_function] [ltm_num_runs]"
    echo ""
    echo "Arguments:"
    echo "  approach           Which approach to evaluate: stm, ltm, or both (default: both)"
    echo "  submodular_function  For STM: facility_location, log_determinant, graph_cut (default: facility_location)"
    echo "  ltm_num_runs       For LTM: number of runs to evaluate, starting from run 1 (default: 10)"
    echo ""
    echo "Examples:"
    echo "  $0                  # Evaluate both STM and LTM"
    echo "  $0 stm              # Evaluate only STM"
    echo "  $0 ltm              # Evaluate only LTM"
    echo "  $0 ltm facility_location 3  # Evaluate LTM with first 3 runs"
    echo "  $0 stm log_determinant  # Evaluate STM with log determinant function"
    exit 1
}

if [ "$1" == "-h" ] || [ "$1" == "--help" ]; then
    usage
fi

echo "========================================"
echo "STM/LTM Evaluation Pipeline"
echo "========================================"
echo "Root directory: $ROOT_DIR"
echo "Approach: $APPROACH"
if [ "$APPROACH" == "stm" ] || [ "$APPROACH" == "both" ]; then
    echo "Submodular function: $SUBMODULAR_FUNCTION"
fi
if [ "$APPROACH" == "ltm" ] || [ "$APPROACH" == "both" ]; then
    echo "LTM runs: 1 to $LTM_NUM_RUNS"
fi
echo "========================================"

# Run STM evaluation
run_stm_evaluation() {
    echo ""
    echo "Running STM Evaluation"
    echo "----------------------------------------"

    echo "Evaluating per version..."
    python3 "$SCRIPT_DIR/STM/evaluate_per_version.py" "$ROOT_DIR" "$SUBMODULAR_FUNCTION"

    echo "Evaluating per project..."
    python3 "$SCRIPT_DIR/STM/evaluate_per_project.py" "$ROOT_DIR" "$SUBMODULAR_FUNCTION"

    echo "STM evaluation complete."
}

# Run LTM evaluation
run_ltm_evaluation() {
    echo ""
    echo "Running LTM Evaluation"
    echo "----------------------------------------"

    echo "Evaluating per version (runs 1 to $LTM_NUM_RUNS)..."
    python3 "$SCRIPT_DIR/LTM/evaluate_per_version.py" "$ROOT_DIR" "$LTM_NUM_RUNS"

    echo "Evaluating per project..."
    python3 "$SCRIPT_DIR/LTM/evaluate_per_project.py" "$ROOT_DIR"

    echo "LTM evaluation complete."
}

# Run comparison
run_comparison() {
    echo ""
    echo "Running Comparison Analysis"
    echo "----------------------------------------"

    echo "Comparing STM vs LTM..."
    python3 "$SCRIPT_DIR/Comparison/compare_stm_ltm.py" "$ROOT_DIR" "$SUBMODULAR_FUNCTION"

    echo "Generating FDR vs Time plots..."
    python3 "$SCRIPT_DIR/Comparison/plot_fdr_vs_time.py" "$ROOT_DIR" "$SUBMODULAR_FUNCTION"

    echo "Comparison complete."
}

# Execute based on approach
case "$APPROACH" in
    stm)
        run_stm_evaluation
        ;;
    ltm)
        run_ltm_evaluation
        ;;
    both)
        run_stm_evaluation
        run_ltm_evaluation
        # run_comparison
        ;;
    *)
        echo "Unknown approach: $APPROACH"
        usage
        ;;
esac

echo ""
echo "========================================"
echo "Evaluation complete!"
echo "========================================"
echo "Results saved to: $ROOT_DIR/Results/"

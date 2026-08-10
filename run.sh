#!/bin/bash
################################################################################
# SubmodTSO: Unified Experiment Runner
#
# Runs TCP (Test Case Prioritization) and/or TSM (Test Suite Minimization)
# experiments for the SubmodTSO framework.
#
# Usage:
#   ./run.sh --all              # Run both TCP and TSM experiments
#   ./run.sh --tcp              # Run only TCP experiments
#   ./run.sh --tsm              # Run only TSM experiments
#   ./run.sh --all --quick      # Quick mode (reduced repetitions)
#
################################################################################

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TCP_DIR="$SCRIPT_DIR/TCP"
TSM_DIR="$SCRIPT_DIR/TSM"

# Default settings
RUN_TCP=0
RUN_TSM=0
QUICK_MODE=0
DEVICE="${DEVICE:-cuda}"

# TSM-specific options (passed through to TSM/run_all.sh)
SKIP_SETUP=0
SKIP_STM=0
SKIP_LTM=0
SKIP_EVAL=0
SKIP_PLOTS=0
WITH_COMPARISON=0

usage() {
    cat <<EOF
SubmodTSO: Unified Experiment Runner
=====================================

Usage: $0 [options]

Experiment Selection (at least one required):
  --tcp                 Run TCP (Test Case Prioritization) experiments
  --tsm                 Run TSM (Test Suite Minimization) experiments
  --all                 Run both TCP and TSM experiments

Mode Options:
  --quick               Quick mode: 1 repetition for stochastic methods (for testing)
  --device=cuda|cpu     Device for embedding generation (default: cuda)

TSM Stage Control (only applies when --tsm or --all):
  --skip-setup          Skip embedding/similarity generation
  --skip-stm            Skip STM maximization
  --skip-ltm            Skip LTM baseline (genetic algorithm)
  --skip-eval           Skip FDR/MT evaluation
  --skip-plots          Skip plot generation
  --with-comparison     Run STM vs LTM statistical comparison
  --tsm-plots-only      Only regenerate TSM plots (skip all other TSM stages)

Examples:
  $0 --all                      # Full pipeline for both TCP and TSM
  $0 --tcp --quick              # Quick TCP experiments only
  $0 --tsm --skip-setup         # TSM with pre-computed embeddings
  $0 --tsm --tsm-plots-only     # Regenerate TSM plots from existing results
  $0 --all --device=cpu         # Run on CPU (slower)

Output Locations:
  TCP results: $TCP_DIR/output/
  TSM results: $TSM_DIR/Results/

EOF
    exit 1
}

# Parse arguments
for arg in "$@"; do
    case "$arg" in
        --tcp) RUN_TCP=1 ;;
        --tsm) RUN_TSM=1 ;;
        --all) RUN_TCP=1; RUN_TSM=1 ;;
        --quick) QUICK_MODE=1 ;;
        --device=*) DEVICE="${arg#*=}" ;;
        --skip-setup) SKIP_SETUP=1 ;;
        --skip-stm) SKIP_STM=1 ;;
        --skip-ltm) SKIP_LTM=1 ;;
        --skip-eval) SKIP_EVAL=1 ;;
        --skip-plots) SKIP_PLOTS=1 ;;
        --with-comparison) WITH_COMPARISON=1 ;;
        --tsm-plots-only) SKIP_SETUP=1; SKIP_STM=1; SKIP_LTM=1; SKIP_EVAL=1 ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $arg"; usage ;;
    esac
done

# Validate that at least one experiment type is selected
if [ "$RUN_TCP" -eq 0 ] && [ "$RUN_TSM" -eq 0 ]; then
    echo "Error: Please specify at least one experiment type (--tcp, --tsm, or --all)"
    echo ""
    usage
fi

# Print banner
echo ""
echo "╔══════════════════════════════════════════════════════════════════════════════╗"
echo "║                    SubmodTSO: Experiment Runner                              ║"
echo "╚══════════════════════════════════════════════════════════════════════════════╝"
echo ""
echo "Configuration:"
echo "  TCP experiments: $([ $RUN_TCP -eq 1 ] && echo 'YES' || echo 'NO')"
echo "  TSM experiments: $([ $RUN_TSM -eq 1 ] && echo 'YES' || echo 'NO')"
echo "  Quick mode:      $([ $QUICK_MODE -eq 1 ] && echo 'YES' || echo 'NO')"
echo "  Device:          $DEVICE"
echo ""

# Track timing
TOTAL_START=$(date +%s)

################################################################################
# TCP Experiments
################################################################################

if [ "$RUN_TCP" -eq 1 ]; then
    echo ""
    echo "════════════════════════════════════════════════════════════════════════════"
    echo "  PHASE 1: Test Case Prioritization (TCP)"
    echo "════════════════════════════════════════════════════════════════════════════"
    echo ""

    TCP_START=$(date +%s)

    cd "$TCP_DIR"

    # Determine mode
    if [ "$QUICK_MODE" -eq 1 ]; then
        TCP_MODE="quick"
    else
        TCP_MODE="full"
    fi

    echo "Running TCP experiments in $TCP_MODE mode..."
    echo "Working directory: $TCP_DIR"
    echo ""

    # Run TCP experiments
    bash run_all_experiments.sh "$TCP_MODE"

    TCP_END=$(date +%s)
    echo ""
    echo "TCP experiments completed in $((TCP_END - TCP_START)) seconds"
    echo "Results saved to: $TCP_DIR/output/"

    cd "$SCRIPT_DIR"
fi

################################################################################
# TSM Experiments
################################################################################

if [ "$RUN_TSM" -eq 1 ]; then
    echo ""
    echo "════════════════════════════════════════════════════════════════════════════"
    echo "  PHASE 2: Test Suite Minimization (TSM)"
    echo "════════════════════════════════════════════════════════════════════════════"
    echo ""

    TSM_START=$(date +%s)

    cd "$TSM_DIR"

    # Build TSM arguments
    TSM_ARGS=""
    [ "$SKIP_SETUP" -eq 1 ] && TSM_ARGS="$TSM_ARGS --skip-setup"
    [ "$SKIP_STM" -eq 1 ] && TSM_ARGS="$TSM_ARGS --skip-stm"
    [ "$SKIP_LTM" -eq 1 ] && TSM_ARGS="$TSM_ARGS --skip-ltm"
    [ "$SKIP_EVAL" -eq 1 ] && TSM_ARGS="$TSM_ARGS --skip-eval"
    [ "$SKIP_PLOTS" -eq 1 ] && TSM_ARGS="$TSM_ARGS --skip-plots"
    [ "$WITH_COMPARISON" -eq 1 ] && TSM_ARGS="$TSM_ARGS --with-comparison"
    TSM_ARGS="$TSM_ARGS --device=$DEVICE"

    echo "Running TSM experiments..."
    echo "Working directory: $TSM_DIR"
    echo "Arguments: $TSM_ARGS"
    echo ""

    # Run TSM experiments
    bash run_all.sh $TSM_ARGS

    TSM_END=$(date +%s)
    echo ""
    echo "TSM experiments completed in $((TSM_END - TSM_START)) seconds"
    echo "Results saved to: $TSM_DIR/Results/"

    cd "$SCRIPT_DIR"
fi

################################################################################
# Summary
################################################################################

TOTAL_END=$(date +%s)
TOTAL_TIME=$((TOTAL_END - TOTAL_START))

echo ""
echo "╔══════════════════════════════════════════════════════════════════════════════╗"
echo "║                         Experiments Complete                                  ║"
echo "╚══════════════════════════════════════════════════════════════════════════════╝"
echo ""
echo "Total time: ${TOTAL_TIME} seconds ($((TOTAL_TIME / 60)) minutes)"
echo ""
echo "Results:"
[ "$RUN_TCP" -eq 1 ] && echo "  TCP: $TCP_DIR/output/"
[ "$RUN_TSM" -eq 1 ] && echo "  TSM: $TSM_DIR/Results/"
echo ""
echo "To reproduce paper tables:"
[ "$RUN_TCP" -eq 1 ] && echo "  TCP: cd TCP && python3 generate_tables.py && python3 generate_summary.py"
[ "$RUN_TSM" -eq 1 ] && echo "  TSM: cd TSM && python3 generate_summary_tables.py"
echo ""

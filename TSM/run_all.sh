#!/bin/bash
# run_all.sh
# Consolidated end-to-end pipeline: embeddings/similarity -> STM maximization ->
# LTM minimization -> evaluation -> (optional) STM-vs-LTM comparison -> plots.
#
# Each stage delegates to the existing per-stage script/README workflow; this
# file only sequences them and adds skip flags for resuming partway through.

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SETUP_SCRIPT="$ROOT_DIR/Code/Evaluation/Setup/setup.sh"
STM_SCRIPT="$ROOT_DIR/Code/STM/maximize.sh"
LTM_SCRIPT="$ROOT_DIR/Code/LTM/minimize.sh"
EVAL_SCRIPT="$ROOT_DIR/Code/Evaluation/evaluate.sh"
COMPARISON_DIR="$ROOT_DIR/Code/Evaluation/Comparison"

PLOT_SCRIPTS=(
    "generate_fdr_by_testsize.py"
    "generate_stm_fdr_embedding_comparison.py"
    "generate_summary_tables.py"
    "generate_unixcoder_analysis.py"
    "generate_unixcoder_analysis_no_pct.py"
    "scalability.py"
)

SUBMODULAR_FUNCTIONS=("facility_location" "log_determinant" "graph_cut")
LTM_NUM_RUNS=10
DEVICE="${DEVICE:-cuda}"

RUN_SETUP=1
RUN_STM=1
RUN_LTM=1
RUN_EVAL=1
RUN_COMPARISON=0
RUN_PLOTS=1

usage() {
    cat <<EOF
Usage: $0 [options]

Stage toggles (all stages run by default except comparison):
  --skip-setup              Skip embedding/similarity generation
  --skip-stm                Skip STM maximization
  --skip-ltm                Skip LTM minimization
  --skip-eval                Skip evaluation (FDR/MT/TSR)
  --with-comparison          Run the STM-vs-LTM Comparison scripts (opt-in;
                              disabled by default, see Code/Evaluation/Comparison)
  --skip-plots                Skip the final plotting/summary-table scripts
  --plots-only               Shortcut for --skip-setup --skip-stm --skip-ltm --skip-eval

Other options:
  --submodular-functions="f1 f2"  Override the list of STM submodular
                                    functions to run (default: all three)
  --ltm-runs=N                     Number of LTM runs to evaluate (default: 10)
  --device=cuda|cpu                Device for embedding generation (default: cuda)
  -h, --help                       Show this help and exit

Examples:
  $0                                # full pipeline, start to finish
  $0 --skip-setup                   # embeddings/similarity already exist
  $0 --plots-only                   # just regenerate plots/tables from existing Results/
  $0 --device=cpu                   # no GPU available
EOF
    exit 1
}

for arg in "$@"; do
    case "$arg" in
        --skip-setup) RUN_SETUP=0 ;;
        --skip-stm) RUN_STM=0 ;;
        --skip-ltm) RUN_LTM=0 ;;
        --skip-eval) RUN_EVAL=0 ;;
        --with-comparison) RUN_COMPARISON=1 ;;
        --skip-plots) RUN_PLOTS=0 ;;
        --plots-only) RUN_SETUP=0; RUN_STM=0; RUN_LTM=0; RUN_EVAL=0 ;;
        --submodular-functions=*) read -r -a SUBMODULAR_FUNCTIONS <<< "${arg#*=}" ;;
        --ltm-runs=*) LTM_NUM_RUNS="${arg#*=}" ;;
        --device=*) DEVICE="${arg#*=}" ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $arg"; usage ;;
    esac
done

LOG_DIR="$ROOT_DIR/Results/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/run_all_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

stage() {
    local name="$1"; shift
    local start end
    echo ""
    echo "########################################"
    echo "# $name"
    echo "########################################"
    start=$(date +%s)
    "$@"
    end=$(date +%s)
    echo "--- $name finished in $((end - start))s ---"
}

echo "========================================"
echo "STM/LTM Pipeline — run_all.sh"
echo "========================================"
echo "Root directory: $ROOT_DIR"
echo "Log file: $LOG_FILE"
echo "Submodular functions: ${SUBMODULAR_FUNCTIONS[*]}"
echo "LTM runs: $LTM_NUM_RUNS"
echo "Device: $DEVICE"
echo "========================================"

if [ "$RUN_SETUP" -eq 1 ]; then
    stage "Setup: embeddings + similarity" env DEVICE="$DEVICE" bash "$SETUP_SCRIPT"
else
    echo "Skipping setup stage."
fi

if [ "$RUN_STM" -eq 1 ]; then
    for func in "${SUBMODULAR_FUNCTIONS[@]}"; do
        stage "STM maximization ($func)" env SUBMODULAR_FUNCTION="$func" bash "$STM_SCRIPT"
    done
else
    echo "Skipping STM maximization stage."
fi

if [ "$RUN_LTM" -eq 1 ]; then
    stage "LTM minimization" bash "$LTM_SCRIPT"
else
    echo "Skipping LTM minimization stage."
fi

if [ "$RUN_EVAL" -eq 1 ]; then
    for func in "${SUBMODULAR_FUNCTIONS[@]}"; do
        stage "STM evaluation ($func)" bash "$EVAL_SCRIPT" stm "$func"
    done
    stage "LTM evaluation" bash "$EVAL_SCRIPT" ltm graph_cut "$LTM_NUM_RUNS"
else
    echo "Skipping evaluation stage."
fi

if [ "$RUN_COMPARISON" -eq 1 ]; then
    for func in "${SUBMODULAR_FUNCTIONS[@]}"; do
        stage "STM vs LTM comparison ($func)" python3 "$COMPARISON_DIR/compare_stm_ltm.py" "$ROOT_DIR" "$func"
        stage "FDR vs Time plots ($func)" python3 "$COMPARISON_DIR/plot_fdr_vs_time.py" "$ROOT_DIR" "$func"
    done
else
    echo "Skipping optional comparison stage (pass --with-comparison to enable)."
fi

FAILED_PLOTS=()
if [ "$RUN_PLOTS" -eq 1 ]; then
    for script in "${PLOT_SCRIPTS[@]}"; do
        set +e
        stage "Plot: $script" python3 "$ROOT_DIR/$script"
        if [ $? -ne 0 ]; then
            echo "!!! $script failed, continuing with remaining plots !!!"
            FAILED_PLOTS+=("$script")
        fi
        set -e
    done
else
    echo "Skipping plots stage."
fi

echo ""
echo "========================================"
echo "Pipeline complete!"
echo "========================================"
echo "Results: $ROOT_DIR/Results/"
echo "Log: $LOG_FILE"
if [ ${#FAILED_PLOTS[@]} -gt 0 ]; then
    echo "Plot scripts that failed: ${FAILED_PLOTS[*]}"
fi

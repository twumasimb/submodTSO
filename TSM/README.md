# STM: Submodular Test Suite Minimization

This is the replication package for **STM (Submodular Test Minimization)**, a black-box, similarity-based test suite minimization approach that selects a representative subset of test cases by maximizing a submodular set function (Facility Location, Log-Determinant, or Graph-Cut) over code-embedding similarity matrices.

STM is compared against **LTM (Language model-based Test suite Minimization)**, a genetic-algorithm baseline that searches over the same similarity matrices using [pymoo](https://pymoo.org/).

## Quick Start

`run_all.sh` runs the entire pipeline end to end — setup, STM maximization, LTM minimization, evaluation, and all plots/summary tables — in one command:

```bash
bash run_all.sh
```

This is equivalent to running the four `Code/` stages below in order (looping STM maximization/evaluation over all three submodular functions) followed by every script in [Analysis Scripts](#analysis-scripts). It writes a timestamped log to `Results/logs/`.

Useful flags:
- `--skip-setup`, `--skip-stm`, `--skip-ltm`, `--skip-eval`, `--skip-plots` — skip a stage, e.g. to resume a partially completed run
- `--plots-only` — regenerate plots/tables from an existing `Results/` directory without rerunning minimization
- `--device=cpu` — run embedding generation without a GPU (default `cuda`)
- `--submodular-functions="facility_location graph_cut"` — override which STM submodular functions run (default: all three)
- `--ltm-runs=N` — number of LTM runs to evaluate (default `10`)
- `--with-comparison` — also run the `Code/Evaluation/Comparison` STM-vs-LTM scripts (opt-in, off by default)

Run `bash run_all.sh --help` for the full list. See the sections below for what each stage does and how to run it standalone.

## Replication Package Contents

- **Data** — Source code of test cases (Java test methods) for 16 studied projects from [Defects4J](https://github.com/rjust/defects4j), plus fault/test mappings used to compute Fault Detection Rate (FDR).
- **Code** — Scripts to generate code embeddings, compute similarity matrices, run STM/LTM minimization, and evaluate results (FDR, Minimization Time, Time Saving Rate).
- **Results** — Minimization and evaluation outputs, summary tables, and comparison plots for STM vs. LTM.
- Top-level Python scripts for cross-cutting analysis (embedding comparison, scalability, bootstrap statistical tests) used to produce the paper's figures and tables.

## Data

`Data/TestMethods/<Project>/<version>.csv` contains the test methods for each project version, and `Data/faults_tests.csv` maps each known fault to the test cases that detect it. `Data/projects.csv` lists 17 candidate [Defects4J](https://github.com/rjust/defects4j) projects, but the study focuses on 16 of them (Chart, Cli, Codec, Collections, Compress, Csv, Gson, JacksonCore, JacksonDatabind, JacksonXml, Jsoup, JxPath, Lang, Math, Mockito, Time) — `Closure` is excluded throughout the pipeline (`maximize.sh`, `minimize.sh`, and the evaluation/comparison scripts all filter it out explicitly).

Generated artifacts (not checked in) are written to:
- `Data/Embeddings` — per-model test-method embeddings
- `Data/Similarity` — per-model, per-metric similarity matrices (`.npy`) used by both STM and LTM

## Code

### 1. Setup — Embeddings & Similarity Matrices

```bash
cd Code/Evaluation/Setup
bash setup.sh
```

This generates embeddings for each test method using four language models (CodeBERT, GraphCodeBERT, UniXcoder, StarEncoder) via `generate_embeddings.py`, then computes cosine and Euclidean similarity matrices via `compute_similarity.py`. Set `DEVICE=cpu` (default `cuda`) to run without a GPU. Embedding generation is skipped for models that already have output in `Data/Embeddings`.

### 2. STM — Submodular Maximization

```bash
cd Code/STM
bash maximize.sh
```

For each project, embedding model, similarity measure, and minimization budget (25%, 50%, 75%), `maximize.py` selects a subset of test cases by greedily maximizing a submodular function (`Code/STM/submodular_functions.py`: `FacilityLocation`, `LogDeterminant`, or `GraphCut`) over the corresponding similarity matrix. Since STM is deterministic, each configuration is run once. The submodular function can be set with the `SUBMODULAR_FUNCTION` env var (default `graph_cut`); run it once per function (`facility_location`, `log_determinant`, `graph_cut`) to get the full set of results the plots in [Analysis Scripts](#analysis-scripts) expect — `run_all.sh` does this automatically. Results are written to `Results/STM/Maximization`.

### 3. LTM — Genetic Algorithm Baseline

```bash
cd Code/LTM
bash minimize.sh
```

`GA.py` searches for a minimal test subset using a genetic algorithm (pymoo) over the same similarity matrices, across all three budgets (25%, 50%, 75%). Because the GA is stochastic, each configuration is run 10 times. Results are written to `Results/LTM/Minimization`. This stage is the most expensive part of the pipeline (budgets × runs × models × similarity measures × projects) — expect a long runtime.

### 4. Evaluation

```bash
cd Code/Evaluation
bash evaluate.sh [approach] [submodular_function] [ltm_num_runs]
```

- `approach`: `stm`, `ltm`, or `both` (default `stm`)
- `submodular_function`: `facility_location`, `log_determinant`, or `graph_cut` — used for STM (default `graph_cut`)
- `ltm_num_runs`: number of LTM runs to include, 1–10 (default `10`)

This computes FDR and Minimization Time (MT) per project version and per project for STM (`Code/Evaluation/STM`) and LTM (`Code/Evaluation/LTM`), and writes results to `Results/STM/Evaluation` and `Results/LTM/Evaluation`. Note that per-version FDR is either 0 or 1 (whether the fault was detected), while per-project FDR is averaged across faults and ranges from 0 to 1. Run `evaluate.sh stm <function>` once per submodular function (as with maximization) so `Results/STM/Evaluation` has all three before running the Analysis Scripts — `run_all.sh` does this automatically.

`Code/Evaluation/Comparison` contains scripts to compare STM against LTM directly: `compare_stm_ltm.py`, `statistical_analysis.py`, `scalability_analysis.py`, `create_comparison_tables.py`, and `plot_fdr_vs_time.py`. These are not required for the Analysis Scripts below (which read `Results/STM|LTM/Evaluation` directly) and are opt-in in `run_all.sh` via `--with-comparison`; `compare_stm_ltm.py` and `plot_fdr_vs_time.py` take `<root_path> [submodular_function]`, while `statistical_analysis.py` and `create_comparison_tables.py` expect a pre-built comparison CSV (`Summary - FDR&MT&TSR - Results - STM vs LTM - <budget>% budget.csv`) as input and are meant to be run manually.

## Analysis Scripts

The top-level Python scripts aggregate results from `Results/` into the summary tables and figures used in the paper:

- `generate_summary_tables.py` — Per-project FDR/MT/TSR summary tables comparing STM and LTM (`Results/Summary`).
- `generate_unixcoder_analysis.py` — FDR/MT bar plots for the UniXcoder embedding model (`Results/UniXCoder_Results`).
- `generate_stm_fdr_embedding_comparison.py` — Compares STM's FDR across embedding models per budget (`Results/STM_FDR_Embedding_Comparison`).
- `generate_fdr_by_testsize.py` — Grouped bar chart of median FDR by test-suite size (Small/Medium/Large) per budget, across STM's three submodular functions and LTM.
- `scalability.py` — FDR/time trends as a function of project size (`Results/Scalability`).

All of these are run automatically (in the order above) by `run_all.sh`. They hardcode a `BASE` path at the top of the file relative to the repo root — update it if you move the scripts.

For bootstrap confidence-interval / Cliff's delta comparisons between STM and LTM's FDR distributions, see `Code/Evaluation/Comparison/statistical_analysis.py` (run manually; requires a pre-built comparison CSV, see [Evaluation](#4-evaluation)).

## Requirements

Python 3.10+ with: `torch`, `transformers`, `pymoo`, `scikit-learn`, `numpy`, `pandas`, `scipy`, `matplotlib`, `tqdm`.

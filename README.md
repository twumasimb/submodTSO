# SubmodTSO: Effective Blackbox Test Suite Optimization using Submodular Objectives

A unified framework for black-box regression test optimization using submodular maximization. SubmodTSO formulates both **Test Case Prioritization (TCP)** and **Test Suite Minimization (TSM)** as monotone submodular function maximization, enabling efficient optimization with theoretical guarantees.

## Papers

This repository contains the implementation and experiments for:

1. **FALCON** (ICST 2026): *Efficient Test Case Prioritization via Submodular Optimization*
   [IEEE Xplore](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=11600521)

2. **SubmodTSO** (IEEE TSE - Under Review): *Effective Blackbox Test Suite Optimization using Submodular Objectives*
   Extends FALCON to a unified framework for both TCP and TSM.

## Key Contributions

- **Unified Framework**: First submodular optimization framework for both TCP and TSM
- **Three Submodular Functions**: Facility Location, Log-Determinant, Graph-Cut
- **Theoretical Guarantees**: (1-1/e)-approximation for TSM
- **Superior Performance**:
  - TCP: 7-22 percentage points higher APFD than FAST
  - TSM: 12-26x faster than LTM with comparable fault detection rate

## Quick Start

### Requirements

- Python 3.10+
- CUDA-capable GPU (recommended)
- ~50GB disk space for embeddings/similarity matrices

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd submodTSO

# Install dependencies
pip install -r requirements.txt
```

### Run All Experiments

```bash
# Run everything (TCP + TSM)
./run.sh --all

# Run only TCP experiments
./run.sh --tcp

# Run only TSM experiments
./run.sh --tsm

# Quick mode (reduced repetitions for testing)
./run.sh --all --quick
```

## Repository Structure

```
submodTSO/
├── run.sh                    # Main experiment runner
├── TCP/                      # Test Case Prioritization
│   ├── run_all_experiments.sh
│   ├── py/                   # Core algorithms
│   │   ├── submodtcp.py      # Submodular functions (FL, LogDet, GraphCut)
│   │   ├── fast.py           # FAST baseline
│   │   ├── prioritize_method.py  # Main entry point
│   │   └── embedding_generator.py
│   ├── input/                # Defects4J test data
│   └── output/               # Results
├── TSM/                      # Test Suite Minimization
│   ├── run_all.sh
│   ├── Code/
│   │   ├── STM/              # Submodular Test Minimization
│   │   ├── LTM/              # Genetic Algorithm baseline
│   │   └── Evaluation/       # FDR evaluation scripts
│   ├── Data/                 # Test method data (17 projects)
│   └── Results/              # Output results
```

## Reproducing Paper Results

### TCP Experiments (FALCON / SubmodTSO-TCP)

Reproduces Tables IV-VI and Figures 2-4 from the papers.

```bash
cd TCP

# Full experiments (50 reps for stochastic methods)
./run_all_experiments.sh full

# Generate result tables
python3 generate_tables.py
python3 generate_summary.py

# Generate plots
python3 plot_figures.py
```

**Research Questions:**
| RQ | Description | Scripts |
|----|-------------|---------|
| RQ1 | Representation (embedding model & similarity metric) | `plot_rq1.py`, `plot_figures.py` |
| RQ3.1 | TCP effectiveness (APFD comparison with FAST) | `generate_rq3_table.py` |
| RQ3.2 | TCP efficiency (prioritization time) | `generate_rq3_time_table.py` |

### TSM Experiments (SubmodTSO-TSM)

Reproduces Tables III-IV and Figures 1-3 from the TSE paper.

```bash
cd TSM

# Full pipeline
./run_all.sh

# Or run stages individually:
./run_all.sh --skip-ltm              # Skip LTM baseline
./run_all.sh --plots-only            # Regenerate plots from existing results
./run_all.sh --with-comparison       # Include STM vs LTM statistical comparison
```

**Research Questions:**
| RQ | Description | Scripts |
|----|-------------|---------|
| RQ1 | Representation (embedding model & similarity metric) | Fig 1 in paper |
| RQ2.1 | TSM fault detection rate | `generate_summary_tables.py` |
| RQ2.2 | TSM minimization time | `scalability.py` |

**Budget Levels:** Experiments run at 25%, 50%, and 75% test suite reduction.

## Datasets

All experiments use **Defects4J v2.0** benchmark:

| Task | Projects | Faulty Versions |
|------|----------|-----------------|
| TCP | 6 (Chart, Closure, Lang, Math, Mockito, Time) | 288 |
| TSM | 16 (excludes Closure for scalability comparison) | 661 |

Test method data is included in `TCP/input/` and `TSM/Data/TestMethods/`.

## Submodular Functions

| Function | Diversity Notion | Best For |
|----------|-----------------|----------|
| **Facility Location** | Representativeness | Best effectiveness-efficiency tradeoff |
| **Log-Determinant** | Volumetric diversity | Highest FDR/APFD (slower) |
| **Graph-Cut** | Representativeness + redundancy penalty | Not recommended |

## Embedding Models

Evaluated models (all 768-dim, 512 token context):
- **UniXcoder** (recommended) - Best APFD/FDR with cosine similarity
- CodeBERT
- GraphCodeBERT
- StarEncoder

## Citation

```bibtex
@inproceedings{mensah2026falcon,
  title={FALCON: Efficient Test Case Prioritization via Submodular Optimization},
  author={Mensah-Boateng, Twumasi and Yuan, Jing and Do, Hyunsook},
  booktitle={2026 IEEE International Conference on Software Testing, Verification and Validation (ICST)},
  pages={566--576},
  year={2026},
  organization={IEEE}
}

@article{mensah2026submodtso,
  title={SubmodTSO: Effective Blackbox Test Suite Optimization using Submodular Objectives},
  author={Mensah-Boateng, Twumasi and Yuan, Jing and Do, Hyunsook},
  journal={IEEE Transactions on Software Engineering},
  year={2026},
  note={Under Review}
}
```

## License

This project is for research purposes. Please cite the papers if you use this code.

## Contact

- Twumasi Mensah-Boateng: twumasimensah-boateng@my.unt.edu
- Jing Yuan: jing.yuan@unt.edu
- Hyunsook Do: hyunsook.do@unt.edu

University of North Texas, Department of Computer Science and Engineering

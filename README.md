# CNN-BiLSTM Network Intrusion Detection under Class Imbalance

This repository contains the code used for the experiments in the accompanying paper. It implements
a hybrid 1D-CNN–BiLSTM classifier for multiclass network intrusion detection on UNSW-NB15 (main
experiments) and CIC-IDS2017 (external validation). It also implements the class-imbalance
treatments compared in the paper: interpolation-based oversampling, a conditional GAN, and
cost-sensitive losses.

---

## Contents

- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Data](#data)
- [Quick start](#quick-start)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Method summary](#method-summary)
- [Outputs](#outputs)
- [Statistical analysis and figures](#statistical-analysis-and-figures)
- [Reproducibility notes](#reproducibility-notes)
- [Dataset citations](#dataset-citations)
- [Licence](#licence)

---

## Repository structure

```
cnn-bilstm-nids/
├── README.md
├── LICENSE
├── requirements.txt
├── data/
│   ├── README.md                 # how to obtain and place the datasets (not redistributed)
│   ├── raw/                      # put the original dataset files here
│   └── processed/                # intermediate files created by the code
├── docs/
│   └── experiments.md            # experimental arms, environment variables, output files
├── src/
│   ├── nids_paths.py             # data / results locations
│   ├── preprocessing.py          # UNSW-NB15 loading, 42-feature selection, splits, FoldPreprocessor
│   ├── preprocessing_cicids2017.py  # CIC-IDS2017 loading and 8-class grouping
│   ├── augmentation.py           # SMOTE, SMOTENC, Borderline-SMOTE, ADASYN, CGAN (training folds only)
│   ├── model_definition.py       # CNN-BiLSTM architecture
│   ├── trainer.py                # stratified k-fold training, model selection, test evaluation
│   ├── run_experiments.py        # runs one experimental arm over several seeds and aggregates results
│   ├── run_all.py                # runs all arms in priority order (resumable)
│   ├── stats_tests.py            # paired tests, confidence intervals, Holm correction
│   ├── collect_results.py        # collects all arms into one Excel workbook / CSV tables
│   └── main.py                   # single run (one seed), mainly for debugging
├── scripts/
│   └── plotting/                 # re-draw figures from the saved CSV files
└── results/                      # experiment outputs (created at run time)
```

## Installation

Python 3.9 or later is required. A CUDA-capable GPU is strongly recommended; training on a CPU is
considerably slower.

Clone or download this repository, then run the following from its root folder:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To use a GPU, install the CUDA build of PyTorch that matches your driver (see
<https://pytorch.org/get-started/locally/>) before installing the remaining requirements.

Figures use the Times New Roman font. If it is not installed (common on Linux), Matplotlib prints
`findfont` warnings and falls back to a default font. The results are not affected.

## Data

The datasets are **not** included in this repository. Download them from their original providers
and place them under `data/raw/` as described in [`data/README.md`](data/README.md).

## Quick start

All commands are run from the repository root.

```bash
python src/run_all.py --check     # check packages, GPU and data files; no training
python src/run_all.py --quick     # smoke test: 2 arms × 2 seeds × 2 folds × 1 epoch
python src/run_all.py --dry-run   # list the arms that would be run
```

The `--quick` results only confirm that the pipeline runs end to end. They are not the results
reported in the paper.

## Reproducing the experiments

Experiments are organised into *arms*: one configuration, such as Baseline or SMOTE level 1, run over
several random seeds. The arms are grouped into three priority tiers:

| Tier | Content | Seeds per arm | Command |
|------|---------|---------------|---------|
| 1 | Baseline, SMOTE-1, SMOTENC-1, CGAN-1, weighted cross-entropy, focal loss | 10 | `python src/run_all.py --tier 1` |
| 2 | Augmentation levels 2 and 3, Borderline-SMOTE, ADASYN, feature-order permutation | 5 | `python src/run_all.py --tier 2` |
| 3 | Time-window split, official UNSW-NB15 split, CIC-IDS2017 external validation | 5 | `python src/run_all.py --tier 3` |

```bash
python src/run_all.py --tier 1 2 3          # everything
python src/run_all.py --only smote-1        # a single arm
python src/run_all.py --tier 1 --amp        # mixed precision on GPU (faster)
```

Completed arms (an output folder that already contains `summary_mean_std.csv`) are skipped
automatically, so an interrupted run can be resumed with the same command. Use `--force` to re-run.
After the runs, `stats_tests.py` (tier-1 comparisons) and `collect_results.py` are executed automatically.

A single arm can also be run directly through environment variables, for example:

```bash
# Linux / macOS
NIDS_AUGMENTATION=smote NIDS_AUG_LEVEL=1 NIDS_NUM_RUNS=10 python src/run_experiments.py
```
```powershell
# Windows PowerShell
$env:NIDS_AUGMENTATION="smote"; $env:NIDS_AUG_LEVEL="1"; $env:NIDS_NUM_RUNS="10"; python src/run_experiments.py
```

The full list of arms, environment variables and their defaults is given in
[`docs/experiments.md`](docs/experiments.md).

## Method summary

**Pre-processing (`preprocessing.py`).** The four raw UNSW-NB15 CSV files are merged and mapped to
the 42 features of the official training/testing sets. Identifier fields (IP addresses, ports,
timestamps) are removed. A stratified 75/25 development/test split is used by default
(`random_state = 42`). No statistic is fitted at this stage. Median imputation, categorical
vocabularies and standardisation are fitted by `FoldPreprocessor` on the training folds only, and
then applied unchanged to the validation fold and the test set.

**Class-imbalance treatments (`augmentation.py`, `trainer.py`).** Oversampling is applied to the
training folds only, after pre-processing. Validation folds and the test set are never augmented.
Implemented options:

- SMOTE, Borderline-SMOTE and ADASYN, followed by a legalisation step: categorical values are
  copied from the nearest real record of the same class, and integer-valued features are rounded
  and clipped to the training range
- SMOTENC
- a conditional GAN with categorical soft-max heads and discriminator-based filtering
- class-weighted cross-entropy and focal loss (γ = 2)

Target sizes per class for each augmentation level are defined in `LEVEL_TARGETS`.

**Model (`model_definition.py`).**
Conv1d(1→64, k = 3) → BN → ReLU → Conv1d(64→128, k = 3) → BN → ReLU → MaxPool(2) →
BiLSTM(hidden = 64 per direction) → FC(128) → ReLU → Dropout(0.3) → FC(number of classes).

**Training and model selection (`trainer.py`).** Stratified 5-fold cross-validation on the
development set, using Adam (learning rate 1e-3), batch size 256, at most 30 epochs and early
stopping with a patience of 6. The checkpoint with the highest validation selection score
(0.4 × macro-recall + 0.3 × macro-F1 + 0.3 × accuracy) across all folds is evaluated once on the
held-out test set.

## Outputs

Each arm writes to `results/experiments_<arm>_<N>runs/`:

- `seed_<k>/`: model weights, the fitted pre-processor, `test_metrics.json`, `per_class_metrics.csv`,
  the confusion matrix, ROC data and the augmentation log
- `all_test_metrics.csv` and `summary_mean_std.csv`: per-seed metrics and their mean ± standard
  deviation
- `average_normalized_confusion_matrix.png` / `_percent.csv`, plus per-class and macro-average ROC
  curves with standard-deviation bands
- `selection_sensitivity_summary.csv`: test performance of checkpoints selected with alternative
  selection-score weights

`python src/collect_results.py` gathers all arms into `results/revision_results.xlsx`, with one sheet per
results table (mean ± SD as 0–1 decimals; differences in percentage points). The same tables are
also saved as CSV files in `results/revision_results_csv/`.

Logs are written to `results/logs/`. See [`docs/experiments.md`](docs/experiments.md) for a full list.

## Statistical analysis and figures

```bash
python src/stats_tests.py --baseline results/experiments_baseline_10runs \
    --arms results/experiments_smote-1_10runs results/experiments_cgan-1_10runs \
    --out results/stats_results
```

Runs are paired by seed. For each metric the script reports the mean paired difference in
percentage points with t-based and bootstrap 95% confidence intervals. The primary test is the
paired t-test or the Wilcoxon signed-rank test, chosen by a Shapiro–Wilk test on the differences.
It also reports Holm-adjusted p-values and Cohen's d<sub>z</sub>.

Figures can be re-drawn from the saved CSV files without re-training:

```bash
python scripts/plotting/plot_average_normalized_confusion_matrix.py \
    --csv results/experiments_baseline_10runs/average_normalized_confusion_matrix_percent.csv \
    --out results/confusion_matrix_baseline.png
python scripts/plotting/plot_per_class_average_roc_curve.py \
    --csv results/experiments_baseline_10runs/per_class_average_roc_curve_with_std.csv \
    --out results/roc_baseline.png
```

`plot_mean_normalized_confusion_matrix.py` takes the same input and uses an enlarged layout for
binary (2-class) matrices.

## Reproducibility notes

- Seeds `1, …, N` are used for the N runs of each arm. The development/test split
  (`random_state = 42`) and the cross-validation partition (`random_state = 42`) are fixed, so every
  arm is evaluated on identical folds and an identical test set.
- Python, NumPy and PyTorch seeds are set for every run. cuDNN is not forced into deterministic
  mode, so results on a GPU may differ slightly between hardware and driver versions. Reported
  values are means and standard deviations over seeds.

## Dataset citations

If you use this code, please also cite the datasets:

- N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection
  systems (UNSW-NB15 network data set)," *Military Communications and Information Systems
  Conference (MilCIS)*, 2015.
- I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward generating a new intrusion detection
  dataset and intrusion traffic characterization," *Proc. 4th International Conference on
  Information Systems Security and Privacy (ICISSP)*, 2018.

## Licence

The code is released under the MIT Licence (see [`LICENSE`](LICENSE)). The datasets are subject to
the terms of their respective providers.

# Experiment reference

This document lists the experimental arms defined in `src/run_all.py`, the environment variables
that control a run, and the files each run produces.

## Experimental arms

Output folders are created under `results/`.

| Tier | Arm | Seeds | Output folder |
|------|-----|-------|---------------|
| 1 | Baseline | 10 | `experiments_baseline_10runs` |
| 1 | SMOTE-1 | 10 | `experiments_smote-1_10runs` |
| 1 | SMOTENC-1 | 10 | `experiments_smotenc-1_10runs` |
| 1 | CGAN-1 | 10 | `experiments_cgan-1_10runs` |
| 1 | Weighted cross-entropy | 10 | `experiments_baseline_weighted_ce_10runs` |
| 1 | Focal loss | 10 | `experiments_baseline_focal_10runs` |
| 2 | SMOTE-2 / SMOTE-3 | 5 | `experiments_smote-2_5runs`, `experiments_smote-3_5runs` |
| 2 | SMOTENC-2 / SMOTENC-3 | 5 | `experiments_smotenc-2_5runs`, `experiments_smotenc-3_5runs` |
| 2 | CGAN-2 / CGAN-3 | 5 | `experiments_cgan-2_5runs`, `experiments_cgan-3_5runs` |
| 2 | Borderline-SMOTE-1 | 5 | `experiments_borderline-1_5runs` |
| 2 | ADASYN-1 | 5 | `experiments_adasyn-1_5runs` |
| 2 | Feature-order permutation | 5 | `experiments_baseline_featperm_5runs` |
| 3 | Time-window split (Baseline, SMOTE-1, SMOTENC-1, CGAN-1) | 5 | `experiments_<arm>_time_group_5runs` |
| 3 | Official UNSW-NB15 split (Baseline, SMOTE-1, SMOTENC-1, CGAN-1) | 5 | `experiments_<arm>_official_5runs` |
| 3 | CIC-IDS2017 (Baseline, SMOTE-1, CGAN-1, Weighted CE) | 5 | `experiments_<arm>_CICIDS2017_5runs` |

The official-split arms require `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv`. The
CIC-IDS2017 arms require the CIC-IDS2017 CSV folder (see `data/README.md`). If these files are
missing, the corresponding arms are skipped and marked as such in `results/logs/run_all_status.json`.

## Augmentation target sizes (UNSW-NB15)

Per-fold target number of training records for each oversampled class (`LEVEL_TARGETS` in
`src/augmentation.py`). Classes that already exceed the target are left unchanged.

| Level | Analysis | Backdoors | Shellcode | Worms |
|-------|----------|-----------|-----------|-------|
| 1 | 8,000 | 8,000 | 8,000 | 1,000 |
| 2 | 16,000 | 16,000 | 16,000 | 2,000 |
| 3 | 32,000 | 32,000 | 32,000 | 4,000 |

For CIC-IDS2017, the oversampled classes are Bot, WebAttack, Infiltration and BruteForce. The level-1
target is 8,000 if the class has at least 500 training records and 1,000 otherwise, and it doubles
at each level.

## Environment variables

`run_all.py` sets these automatically for each arm. They can also be set by hand when calling
`src/run_experiments.py` or `src/main.py` directly.

### Locations

| Variable | Default | Meaning |
|----------|---------|---------|
| `NIDS_DATA_DIR` | `data/raw` | raw dataset files |
| `NIDS_PROCESSED_DIR` | `data/processed` | merged UNSW-NB15 CSV |
| `NIDS_RESULTS_DIR` | `results` | experiment outputs and logs |
| `NIDS_CIC_DIR` | `data/raw/MachineLearningCVE` | CIC-IDS2017 CSV folder |

### Data and split

| Variable | Default | Options / meaning |
|----------|---------|-------------------|
| `NIDS_DATASET` | `UNSW_NB15` | `UNSW_NB15`, `CICIDS2017` |
| `NIDS_SPLIT` | `stratified` | `stratified` (75/25), `time_group` (capture time windows kept on one side), `official` (UNSW-NB15 training/testing sets) |
| `NIDS_TIME_WINDOW_SEC` | `300` | window length for `time_group` |
| `NIDS_DEDUP` | `0` | `1` = remove exact duplicates (features + label) before splitting (UNSW-NB15 only) |
| `NIDS_LEGACY_ROW_FILTER` | `0` | `1` = reproduce the earlier filter that removed Normal records with ≥ 3 missing fields |

### Class-imbalance treatment

| Variable | Default | Options / meaning |
|----------|---------|-------------------|
| `NIDS_AUGMENTATION` | `none` | `none`, `smote_raw` (SMOTE without legalisation), `smote`, `smotenc`, `borderline`, `adasyn`, `cgan` |
| `NIDS_AUG_LEVEL` | `1` | `1`, `2`, `3` (target sizes above) |
| `NIDS_CGAN_FILTER_Q` | `0.10` | quantile of discriminator scores on held-out real records used as the acceptance threshold |
| `NIDS_LOSS` | `ce` | `ce`, `weighted_ce`, `focal` |
| `NIDS_CLASS_WEIGHT_MODE` | `balanced` | `balanced`, `sqrt` (for `weighted_ce`) |
| `NIDS_FOCAL_GAMMA` | `2.0` | focusing parameter of the focal loss |

### Training

| Variable | Default | Meaning |
|----------|---------|---------|
| `NIDS_NUM_RUNS` | `5` | number of seeds (seeds `1 … N`) |
| `NIDS_EPOCHS` | `30` | maximum epochs per fold |
| `NIDS_FOLDS` | `5` | cross-validation folds |
| `NIDS_PATIENCE` | `6` | early-stopping patience (epochs) |
| `NIDS_AMP` | `0` | `1` = mixed precision on GPU |
| `NIDS_FEATURE_PERMUTATION` | `0` | `1` = fixed random permutation of the feature order (ablation) |
| `NIDS_ARM_NAME` | — | override the output folder name |
| `NIDS_SEED` | `42` | seed for `src/main.py` only (`run_experiments.py` sets seeds explicitly) |

## Output files

### Per seed: `results/experiments_<arm>/seed_<k>/`

| File | Content |
|------|---------|
| `test_metrics.json` | accuracy, macro precision/recall/F1, macro AUC, Normal FPR, macro FPR, attack detection rate, run time, run configuration |
| `per_class_metrics.csv` | precision, recall, F1, support and FPR per class |
| `classification_report.csv` | scikit-learn classification report |
| `confusion_matrix.png`, `confusion_matrix_data.npz` | raw and row-normalised confusion matrix |
| `roc_curve.png`, `roc_macro_data.npz` | one-vs-rest ROC curves |
| `test_predictions.npz` | true and predicted test labels (used for the test-set bootstrap) |
| `augmentation_log.json` | per fold: generated counts, validity checks before and after legalisation, CGAN training and filtering statistics |
| `selection_sensitivity.json` | test performance of checkpoints selected under alternative selection-score weights |
| `final_model.pth`, `final_preprocessor.pkl` | selected model weights and the pre-processor fitted on its training folds |

### Per arm: `results/experiments_<arm>/`

| File | Content |
|------|---------|
| `all_test_metrics.csv` / `.xlsx` | one row per seed |
| `summary_mean_std.csv` / `.xlsx` | mean ± standard deviation across seeds |
| `average_normalized_confusion_matrix.png` / `_percent.csv` | row-normalised confusion matrix averaged across seeds |
| `macro_average_roc_curve_with_std.csv` / `.json` | macro-average ROC curve with a ±1 SD band |
| `per_class_average_roc_curve_with_std.png` / `.csv` | per-class ROC curves with ±1 SD bands |
| `per_class_average_roc_auc_summary.csv` | per-class AUC (mean, SD) |
| `selection_sensitivity_summary.csv` | alternative selection weights, aggregated across seeds |
| `preprocessing_summary.json`, `preprocessing_stats.xlsx`, `train_test_class_distribution.png` | split sizes and class distributions |

### Statistics: `results/stats_results/`

| File | Content |
|------|---------|
| `paired_tests_vs_baseline.csv` | per arm and metric: mean paired difference (percentage points), t and bootstrap 95% CIs, Shapiro–Wilk p, paired t p, Wilcoxon p, primary p, Holm-adjusted p, Cohen's d<sub>z</sub> |
| `testset_bootstrap_ci.csv` | per run: test-set bootstrap 95% CI (2,000 resamples) for macro-F1 and Normal FPR |

### Summary tables: `results/revision_results.xlsx` and `results/revision_results_csv/`

Created by `python src/collect_results.py`, which runs automatically at the end of `run_all.py`.
Each sheet is also saved as a CSV file.

| Sheet | Content |
|-------|---------|
| `T10_main_all_arms` | main metrics (mean ± SD) for all UNSW-NB15 stratified-split arms |
| `T12_per_class_recall` / `_FPR` / `_precision` | per-class metrics (mean ± SD) for the same arms |
| `T14_paired_tests` | copy of `stats_results/paired_tests_vs_baseline.csv` |
| `T16_split_robustness` | time-window and official-split arms with their stratified-split counterparts |
| `T17_selection_weights` | test performance under alternative selection-score weights |
| `T18_CICIDS2017` / `T18_CIC_per_class_recall` | CIC-IDS2017 external validation |
| `augmentation_logs` | generated counts per seed and fold, and CGAN filtering statistics |
| `testset_bootstrap_CI` | copy of `stats_results/testset_bootstrap_ci.csv` |
| `run_status` | status and duration of each arm |

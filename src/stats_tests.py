"""Q7: paired significance tests, confidence intervals and multiple-comparison correction.

Usage:
    python src/stats_tests.py --baseline results/experiments_baseline_10runs \
        --arms results/experiments_smote-1_10runs results/experiments_smotenc-1_10runs results/experiments_cgan-1_10runs ...

For every arm vs. the baseline and every metric:
  * runs are paired by seed (same seed => identical CV partition and identical initialisation stream);
  * mean paired difference (percentage points) with a t-based 95 % CI and a percentile bootstrap
    95 % CI (10,000 resamples of the paired differences);
  * Shapiro-Wilk on the differences decides the primary test: paired t-test if p >= 0.05,
    otherwise Wilcoxon signed-rank (exact). Both p-values are always reported;
  * Holm-Bonferroni correction over all arms within each metric (family = comparisons vs baseline);
  * Cohen's d_z effect size.
With n = 5 pairs the smallest attainable two-sided Wilcoxon p is 0.0625, hence >= 10 seeds are
recommended for the main comparisons.
Additionally, a test-set bootstrap CI (2,000 resamples of test records) of macro-F1 and normal-FPR
is computed for every run from test_predictions.npz.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "normal_fpr", "macro_fpr", "selection_score"]


def load_arm(path):
    df = pd.read_csv(Path(path) / "all_test_metrics.csv")
    return df.set_index("seed").sort_index()


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_tests(base, arm, rng, n_boot=10000):
    d = arm - base
    n = len(d)
    mean = d.mean()
    sd = d.std(ddof=1) if n > 1 else 0.0
    tcrit = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
    boot = rng.choice(d, size=(n_boot, n), replace=True).mean(axis=1)
    shapiro_p = stats.shapiro(d).pvalue if n >= 3 and sd > 0 else np.nan
    t_p = stats.ttest_rel(arm, base).pvalue if sd > 0 else np.nan
    try:
        w_p = stats.wilcoxon(arm, base, method="exact").pvalue if np.any(d != 0) else 1.0
    except ValueError:
        w_p = np.nan
    primary = "paired_t" if (np.isnan(shapiro_p) or shapiro_p >= 0.05) else "wilcoxon"
    return {
        "n_pairs": n, "mean_diff_pp": mean * 100, "ci95_t_low_pp": (mean - tcrit * sd / np.sqrt(n)) * 100,
        "ci95_t_high_pp": (mean + tcrit * sd / np.sqrt(n)) * 100,
        "ci95_boot_low_pp": np.percentile(boot, 2.5) * 100, "ci95_boot_high_pp": np.percentile(boot, 97.5) * 100,
        "shapiro_p": shapiro_p, "paired_t_p": t_p, "wilcoxon_p": w_p, "primary_test": primary,
        "primary_p": t_p if primary == "paired_t" else w_p, "cohens_dz": mean / sd if sd > 0 else np.nan,
    }


def testset_bootstrap(run_dir, normal_index=0, n_boot=2000, seed=0):
    path = Path(run_dir) / "test_predictions.npz"
    if not path.exists():
        return None
    z = np.load(path)
    yt, yp = z["y_true"].astype(int), z["y_pred"].astype(int)
    k = int(max(yt.max(), yp.max()) + 1)
    rng = np.random.default_rng(seed)

    def scores(idx):
        cm = np.bincount(yt[idx] * k + yp[idx], minlength=k * k).reshape(k, k).astype(float)
        tp = np.diag(cm)
        prec = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
        rec = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
        nfpr = 1 - cm[normal_index, normal_index] / cm[normal_index].sum()
        return f1.mean(), nfpr

    base = scores(np.arange(len(yt)))
    boots = np.array([scores(rng.integers(0, len(yt), len(yt))) for _ in range(n_boot)])
    return {"macro_f1": base[0], "macro_f1_ci_low": np.percentile(boots[:, 0], 2.5),
            "macro_f1_ci_high": np.percentile(boots[:, 0], 97.5), "normal_fpr": base[1],
            "normal_fpr_ci_low": np.percentile(boots[:, 1], 2.5), "normal_fpr_ci_high": np.percentile(boots[:, 1], 97.5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", default="stats_results")
    ap.add_argument("--skip-testset-bootstrap", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(2026)

    base = load_arm(args.baseline)
    rows = []
    for arm_dir in args.arms:
        arm = load_arm(arm_dir)
        common = base.index.intersection(arm.index)
        for metric in METRICS:
            if metric not in base.columns or metric not in arm.columns:
                continue
            r = paired_tests(base.loc[common, metric].to_numpy(float), arm.loc[common, metric].to_numpy(float), rng)
            rows.append({"arm": Path(arm_dir).name, "metric": metric,
                         "baseline_mean": base.loc[common, metric].mean(), "arm_mean": arm.loc[common, metric].mean(), **r})
    res = pd.DataFrame(rows)
    res["holm_p"] = np.nan
    for metric, idx in res.groupby("metric").groups.items():
        res.loc[idx, "holm_p"] = holm(res.loc[idx, "primary_p"].fillna(1.0).to_numpy())
    res["significant_0.05_holm"] = res["holm_p"] < 0.05
    res.to_csv(out / "paired_tests_vs_baseline.csv", index=False, encoding="utf-8-sig")

    if not args.skip_testset_bootstrap:
        boot_rows = []
        for arm_dir in [args.baseline] + list(args.arms):
            for run_dir in sorted(Path(arm_dir).glob("seed_*")):
                r = testset_bootstrap(run_dir)
                if r:
                    boot_rows.append({"arm": Path(arm_dir).name, "run": run_dir.name, **r})
        if boot_rows:
            pd.DataFrame(boot_rows).to_csv(out / "testset_bootstrap_ci.csv", index=False, encoding="utf-8-sig")
    print(res[["arm", "metric", "mean_diff_pp", "ci95_t_low_pp", "ci95_t_high_pp", "primary_test", "primary_p", "holm_p"]].to_string(index=False))


if __name__ == "__main__":
    main()

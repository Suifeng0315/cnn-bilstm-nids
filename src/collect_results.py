"""Collect the results of all experiments_* folders into one Excel workbook (revision_results.xlsx); each sheet corresponds to one table to be filled in the response document.

Number format: tables use 0–1 decimals, mean ± std (4 decimal places); differences are in percentage points (pp).
Usage (from the repository root): python src/collect_results.py
Reads results/experiments_* and writes results/revision_results.xlsx and results/revision_results_csv/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nids_paths import RESULTS_DIR

ROOT = RESULTS_DIR  # experiments_*, stats_results/ and logs/ are all located under results/
OUT_XLSX = ROOT / "revision_results.xlsx"
MAIN_METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc", "normal_fpr", "macro_fpr",
                "attack_miss_rate", "selection_score", "training_time_min", "inference_time_ms_per_sample"]


def fmt(mean, std, digits=4):
    if pd.isna(mean):
        return ""
    return f"{mean:.{digits}f} ± {std:.{digits}f}" if pd.notna(std) else f"{mean:.{digits}f}"


def arm_label(name):
    s = name.replace("experiments_", "")
    runs = s.rsplit("_", 1)[-1]
    s = s.rsplit("_", 1)[0]
    pretty = {"baseline": "Baseline", "smote": "SMOTE", "smotenc": "SMOTENC", "cgan": "CGAN", "borderline": "Borderline-SMOTE",
              "adasyn": "ADASYN", "smote_raw": "SMOTE (raw)"}
    parts = s.split("_")
    head = parts[0]
    if "-" in head:
        m, lvl = head.rsplit("-", 1)
        head = f"{pretty.get(m, m)}-{lvl}"
    else:
        head = pretty.get(head, head)
    rest = "_".join(parts[1:])
    rest = (rest.replace("weighted_ce", "Weighted CE").replace("focal", "Focal loss").replace("featperm", "feature-order permutation")
            .replace("time_group", "time-window split").replace("official", "official split").replace("dedup", "dedup")
            .replace("CICIDS2017", "CIC-IDS2017"))
    if head == "Baseline" and rest.startswith(("Weighted CE", "Focal loss")):
        head, rest = rest.split("_")[0], "_".join(rest.split("_")[1:])
    return (head + (f" [{rest.replace('_', ', ')}]" if rest else "")) + f" ({runs})"


def load_arms():
    arms = {}
    for d in sorted(ROOT.glob("experiments_*")):
        f = d / "all_test_metrics.csv"
        if f.exists():
            arms[d.name] = {"dir": d, "label": arm_label(d.name), "runs": pd.read_csv(f)}
    return arms


def main_table(arms, filt):
    rows = []
    for name, a in arms.items():
        if not filt(name):
            continue
        df = a["runs"]
        row = {"Experiment": a["label"], "n_runs": len(df)}
        for m in MAIN_METRICS:
            if m in df.columns:
                row[m] = fmt(df[m].mean(), df[m].std(ddof=1) if len(df) > 1 else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def per_class(arms, filt, column):
    rows = []
    for name, a in arms.items():
        if not filt(name):
            continue
        tables = [pd.read_csv(p, index_col=0, encoding="utf-8-sig") for p in sorted(a["dir"].glob("seed_*/per_class_metrics.csv"))]
        if not tables:
            continue
        stacked = pd.concat([t[column] for t in tables], axis=1)
        row = {"Experiment": a["label"]}
        for cls in stacked.index:
            row[cls] = fmt(stacked.loc[cls].mean(), stacked.loc[cls].std(ddof=1) if stacked.shape[1] > 1 else np.nan, 3)
        rows.append(row)
    return pd.DataFrame(rows)


def selection_table(arms):
    rows = []
    for name, a in arms.items():
        f = a["dir"] / "selection_sensitivity_all.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        for w, g in df.groupby("weights", sort=False):
            rows.append({"Experiment": a["label"], "Weights": w,
                         "Macro-F1": fmt(g.test_macro_f1.mean(), g.test_macro_f1.std(ddof=1)),
                         "Macro-R": fmt(g.test_macro_recall.mean(), g.test_macro_recall.std(ddof=1)),
                         "Accuracy": fmt(g.test_accuracy.mean(), g.test_accuracy.std(ddof=1)),
                         "Normal-FPR": fmt(g.test_normal_fpr.mean(), g.test_normal_fpr.std(ddof=1))})
    return pd.DataFrame(rows)


def augmentation_table(arms):
    rows = []
    for name, a in arms.items():
        for f in sorted(a["dir"].glob("seed_*/augmentation_log.json")):
            for log in json.loads(f.read_text(encoding="utf-8")):
                base = {"Experiment": a["label"], "seed": f.parent.name, "fold": log.get("fold"), "time_sec": round(log.get("time_sec", 0), 1)}
                if "classes" in log:  # CGAN
                    for c, v in log["classes"].items():
                        rows.append({**base, "class_index": c, **v})
                else:
                    for c, n in log.get("generated", {}).items():
                        rows.append({**base, "class": c, "generated": n})
    return pd.DataFrame(rows)


def main():
    arms = load_arms()
    if not arms:
        print("No experiments_*/all_test_metrics.csv found; please run the experiments first.")
        return
    is_unsw_strat = lambda n: "time_group" not in n and "official" not in n and "CICIDS" not in n
    sheets = {
        "T10_main_all_arms": main_table(arms, is_unsw_strat),
        "T12_per_class_recall": per_class(arms, is_unsw_strat, "recall"),
        "T12_per_class_FPR": per_class(arms, is_unsw_strat, "fpr"),
        "T12_per_class_precision": per_class(arms, is_unsw_strat, "precision"),
        "T16_split_robustness": main_table(arms, lambda n: "time_group" in n or "official" in n or n in ("experiments_baseline_10runs", "experiments_smote-1_10runs", "experiments_smotenc-1_10runs", "experiments_cgan-1_10runs")),
        "T17_selection_weights": selection_table(arms),
        "T18_CICIDS2017": main_table(arms, lambda n: "CICIDS" in n),
        "T18_CIC_per_class_recall": per_class(arms, lambda n: "CICIDS" in n, "recall"),
        "augmentation_logs": augmentation_table(arms),
    }
    stats = ROOT / "stats_results" / "paired_tests_vs_baseline.csv"
    if stats.exists():
        sheets["T14_paired_tests"] = pd.read_csv(stats)
    boot = ROOT / "stats_results" / "testset_bootstrap_ci.csv"
    if boot.exists():
        sheets["testset_bootstrap_CI"] = pd.read_csv(boot)
    status = ROOT / "logs" / "run_all_status.json"
    if status.exists():
        sheets["run_status"] = pd.DataFrame([{"dir": k, **v} for k, v in json.loads(status.read_text(encoding="utf-8")).items()])
    out_dir = ROOT / "revision_results_csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with pd.ExcelWriter(OUT_XLSX) as w:
            for name, df in sheets.items():
                if not df.empty:
                    df.to_excel(w, sheet_name=name[:31], index=False)
        print(f"Written: {OUT_XLSX}")
    except ImportError:
        print("openpyxl is not installed; writing CSV files only.")
    for name, df in sheets.items():
        if not df.empty:
            df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"CSV files written to {out_dir}; arms collected: {len(arms)}.")


if __name__ == "__main__":
    main()

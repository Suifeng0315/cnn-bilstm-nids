from pathlib import Path
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from nids_paths import DATA_DIR, DEFAULT_CIC_DIR, MERGED_UNSW_CSV, RESULTS_DIR
from preprocessing import preprocess_and_save
from trainer import run_kfold_and_test


def _remove_if_exists(path: Path):
    if path.exists():
        if path.is_file():
            path.unlink()
        else:
            for child in path.rglob("*"):
                if child.is_file():
                    child.unlink()


def clear_run_dir(run_dir: Path):
    patterns = [
        "processed_data.npz",
        "task_config.pkl",
        "final_model.pth",
        "best_fold_*.pth",
        "confusion_matrix.png",
        "confusion_matrix_data.npz",
        "roc_curve.png",
        "roc_macro_data.npz",
        "classification_report.csv",
        "test_metrics.json",
        "train_test_class_distribution.png",
        "scaler.pkl",
        "feature_columns.pkl",
        "categorical_mappings.pkl",
        "preprocessing_summary.json",
        "final_preprocessor.pkl",
        "per_class_metrics.csv",
        "test_predictions.npz",
        "augmentation_log.json",
        "selection_sensitivity.json",
    ]
    for pattern in patterns:
        for path in run_dir.glob(pattern):
            _remove_if_exists(path)


def summarize_metrics(metrics_list):
    numeric_keys = sorted(
        {
            key
            for metrics in metrics_list
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool) and key not in {"seed", "num_test_samples", "aug_level", "selected_fold"}
        }
    )
    summary = {}
    for key in numeric_keys:
        values = np.array([metrics[key] for metrics in metrics_list if metrics.get(key) is not None], dtype=np.float64)
        if values.size == 0:
            summary[key] = {"mean": None, "std": None}
            continue
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        }
    return summary


def _write_excel(df, path: Path, index: bool):
    try:
        import openpyxl  # noqa: F401
    except Exception:
        print(f"Skip Excel export because openpyxl is not available: {path.name}")
        return
    df.to_excel(path, index=index)


def _ensure_same_target_names(reference_names, current_names, artifact_path: Path):
    if reference_names != current_names:
        raise ValueError(f"{artifact_path}: class names differ from the other runs; cannot aggregate across seeds.")


def _apply_publication_style():
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.labelsize": 13,
            "axes.labelweight": "normal",
            "axes.titleweight": "normal",
            "axes.linewidth": 1.0,
            "axes.facecolor": "#FFFFFF",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10.5,
            "figure.dpi": 600,
            "savefig.dpi": 600,
        }
    )


def _format_run_count(run_count: int) -> str:
    return f"{run_count} runs"


def save_average_normalized_confusion_matrix(output_root: Path, run_dirs):
    run_count_text = _format_run_count(len(run_dirs))
    normalized_cms = []
    target_names = None

    for run_dir in run_dirs:
        artifact_path = run_dir / "confusion_matrix_data.npz"
        if not artifact_path.exists():
            raise FileNotFoundError(f"Missing confusion-matrix aggregation file: {artifact_path}")
        artifact = np.load(artifact_path, allow_pickle=True)
        current_target_names = [str(name) for name in artifact["target_names"].tolist()]
        if target_names is None:
            target_names = current_target_names
        else:
            _ensure_same_target_names(target_names, current_target_names, artifact_path)
        normalized_cms.append(artifact["confusion_matrix_row_normalized"].astype(np.float64))

    mean_cm = np.mean(np.stack(normalized_cms, axis=0), axis=0)
    annotation_text = np.vectorize(lambda value: f"{value * 100.0:.1f}%")(mean_cm)

    _apply_publication_style()
    figure_width = max(10, len(target_names) * 0.9)
    figure_height = max(8, len(target_names) * 0.8)
    fig, ax = plt.subplots(figsize=(figure_width, figure_height))
    heatmap = sns.heatmap(
        mean_cm,
        ax=ax,
        annot=annotation_text,
        fmt="",
        cmap=sns.blend_palette(["#F7FBFF", "#D6EAF8", "#7FB3D5", "#2E86C1", "#154360"], as_cmap=True),
        vmin=0.0,
        vmax=1.0,
        xticklabels=target_names,
        yticklabels=target_names,
        linewidths=0.8,
        linecolor="#FFFFFF",
        square=True,
        cbar_kws={"shrink": 0.92, "pad": 0.02},
        annot_kws={"fontsize": 10.5, "color": "#111111"},
    )
    cbar = heatmap.collections[0].colorbar
    cbar.set_label("Normalized Percentage", rotation=90, labelpad=12)
    cbar.set_ticks(np.linspace(0.0, 1.0, 6))
    cbar.set_ticklabels([f"{tick * 100:.0f}%" for tick in np.linspace(0.0, 1.0, 6)])

    ax.set_title("")
    ax.set_ylabel("True Class", labelpad=10, fontweight="normal")
    ax.set_xlabel("Predicted Class", labelpad=10, fontweight="normal")
    ax.tick_params(axis="x", rotation=35)
    for tick_label in ax.get_xticklabels():
        tick_label.set_horizontalalignment("right")
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout(pad=0.4)
    fig.savefig(output_root / "average_normalized_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    mean_cm_percent_df = pd.DataFrame(mean_cm * 100.0, index=target_names, columns=target_names)
    mean_cm_percent_df.to_csv(output_root / "average_normalized_confusion_matrix_percent.csv", encoding="utf-8-sig")
    print(f"{run_count_text}: average normalised confusion matrix saved.")


def save_macro_average_roc_across_runs(output_root: Path, run_dirs):
    run_count_text = _format_run_count(len(run_dirs))
    mean_fpr = np.linspace(0.0, 1.0, 1001)
    interpolated_tprs = []
    macro_aucs = []

    for run_dir in run_dirs:
        artifact_path = run_dir / "roc_macro_data.npz"
        if not artifact_path.exists():
            raise FileNotFoundError(f"Missing ROC aggregation file: {artifact_path}")
        artifact = np.load(artifact_path, allow_pickle=True)
        valid_class_count = int(artifact["valid_class_count"])
        macro_fpr = artifact["macro_fpr"].astype(np.float64)
        macro_tpr = artifact["macro_tpr"].astype(np.float64)
        macro_auc = float(artifact["macro_auc"])
        if valid_class_count == 0 or macro_fpr.size == 0 or macro_tpr.size == 0:
            print(f"{run_dir.name}: no usable ROC curve data; this run is skipped in the ROC aggregation.")
            continue
        interp_tpr = np.interp(mean_fpr, macro_fpr, macro_tpr)
        interp_tpr[0] = 0.0
        interp_tpr[-1] = 1.0
        interpolated_tprs.append(interp_tpr)
        macro_aucs.append(macro_auc)

    if not interpolated_tprs:
        print(f"{run_count_text}: no usable ROC data in any run; the average macro ROC curve was not saved.")
        return

    interpolated_tprs = np.stack(interpolated_tprs, axis=0)
    mean_tpr = interpolated_tprs.mean(axis=0)
    std_tpr = interpolated_tprs.std(axis=0, ddof=1) if interpolated_tprs.shape[0] > 1 else np.zeros_like(mean_tpr)
    mean_tpr[0] = 0.0
    mean_tpr[-1] = 1.0
    std_tpr[0] = 0.0
    std_tpr[-1] = 0.0

    mean_auc = float(np.mean(macro_aucs))
    std_auc = float(np.std(macro_aucs, ddof=1)) if len(macro_aucs) > 1 else 0.0
    lower_tpr = np.clip(mean_tpr - std_tpr, 0.0, 1.0)
    upper_tpr = np.clip(mean_tpr + std_tpr, 0.0, 1.0)

    roc_curve_df = pd.DataFrame(
        {
            "fpr": mean_fpr,
            "mean_tpr": mean_tpr,
            "std_tpr": std_tpr,
            "lower_tpr": lower_tpr,
            "upper_tpr": upper_tpr,
        }
    )
    roc_curve_df.to_csv(output_root / "macro_average_roc_curve_with_std.csv", index=False, encoding="utf-8-sig")
    roc_summary = {
        "num_runs": int(interpolated_tprs.shape[0]),
        "mean_macro_auc": mean_auc,
        "std_macro_auc": std_auc,
    }
    (output_root / "macro_average_roc_curve_with_std.json").write_text(
        json.dumps(roc_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"{run_count_text}: average macro ROC data saved.")


def save_per_class_average_roc_across_runs(output_root: Path, run_dirs):
    run_count_text = _format_run_count(len(run_dirs))
    mean_fpr = np.linspace(0.0, 1.0, 1001)
    class_curve_map = {}
    target_names = None

    for run_dir in run_dirs:
        artifact_path = run_dir / "roc_macro_data.npz"
        if not artifact_path.exists():
            raise FileNotFoundError(f"Missing ROC aggregation file: {artifact_path}")
        artifact = np.load(artifact_path, allow_pickle=True)
        if "per_class_names" not in artifact.files:
            raise KeyError(f"{artifact_path} lacks per-class ROC data; please re-run the experiments to create the new aggregation files.")

        current_target_names = [str(name) for name in artifact["target_names"].tolist()]
        if target_names is None:
            target_names = current_target_names
        else:
            _ensure_same_target_names(target_names, current_target_names, artifact_path)

        per_class_names = [str(name) for name in artifact["per_class_names"].tolist()]
        per_class_fprs = artifact["per_class_fprs"].tolist()
        per_class_tprs = artifact["per_class_tprs"].tolist()
        per_class_aucs = artifact["per_class_aucs"].astype(np.float64).tolist()

        for class_name, class_fpr, class_tpr, class_auc in zip(per_class_names, per_class_fprs, per_class_tprs, per_class_aucs):
            class_fpr = np.asarray(class_fpr, dtype=np.float64)
            class_tpr = np.asarray(class_tpr, dtype=np.float64)
            if class_fpr.size == 0 or class_tpr.size == 0:
                continue
            interp_tpr = np.interp(mean_fpr, class_fpr, class_tpr)
            interp_tpr[0] = 0.0
            interp_tpr[-1] = 1.0
            class_entry = class_curve_map.setdefault(class_name, {"tprs": [], "aucs": []})
            class_entry["tprs"].append(interp_tpr)
            class_entry["aucs"].append(float(class_auc))

    if not class_curve_map:
        print(f"{run_count_text}: no usable per-class ROC data in any run; the per-class average ROC curves were not saved.")
        return

    class_order = [name for name in (target_names or []) if name in class_curve_map]
    remaining_names = sorted(name for name in class_curve_map if name not in class_order)
    class_order.extend(remaining_names)

    plot_records = []
    summary_records = []
    for class_name in class_order:
        class_entry = class_curve_map[class_name]
        class_tprs = np.stack(class_entry["tprs"], axis=0)
        mean_tpr = class_tprs.mean(axis=0)
        std_tpr = class_tprs.std(axis=0, ddof=1) if class_tprs.shape[0] > 1 else np.zeros_like(mean_tpr)
        mean_tpr[0] = 0.0
        mean_tpr[-1] = 1.0
        std_tpr[0] = 0.0
        std_tpr[-1] = 0.0
        lower_tpr = np.clip(mean_tpr - std_tpr, 0.0, 1.0)
        upper_tpr = np.clip(mean_tpr + std_tpr, 0.0, 1.0)
        mean_auc = float(np.mean(class_entry["aucs"]))
        std_auc = float(np.std(class_entry["aucs"], ddof=1)) if len(class_entry["aucs"]) > 1 else 0.0

        plot_records.append(
            {
                "class_name": class_name,
                "num_runs": int(class_tprs.shape[0]),
                "mean_tpr": mean_tpr,
                "std_tpr": std_tpr,
                "lower_tpr": lower_tpr,
                "upper_tpr": upper_tpr,
                "mean_auc": mean_auc,
                "std_auc": std_auc,
            }
        )
        summary_records.append(
            {
                "class_name": class_name,
                "num_runs": int(class_tprs.shape[0]),
                "mean_auc": mean_auc,
                "std_auc": std_auc,
            }
        )

    _apply_publication_style()
    fig, ax = plt.subplots(figsize=(9.0, 7.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#6E6E6E", lw=1.5, label="Chance")
    color_map = plt.get_cmap("tab20b")
    for index, record in enumerate(plot_records):
        color = color_map(index % color_map.N)
        ax.plot(
            mean_fpr,
            record["mean_tpr"],
            color=color,
            lw=2.2,
            alpha=0.95,
            label=f'{record["class_name"]} (AUC = {record["mean_auc"]:.4f} ± {record["std_auc"]:.4f})',
        )
        ax.fill_between(
            mean_fpr,
            record["lower_tpr"],
            record["upper_tpr"],
            color=color,
            alpha=0.14,
            linewidth=0.0,
        )

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    ax.set_xlabel("False Positive Rate", labelpad=8, fontweight="normal")
    ax.set_ylabel("True Positive Rate", labelpad=8, fontweight="normal")
    ax.set_title("")
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.45, color="#A8A8A8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    legend = ax.legend(loc="lower right", frameon=True, borderpad=0.6, handlelength=2.5)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#B8B8B8")
    legend.get_frame().set_linewidth(0.8)

    plt.tight_layout(pad=0.4)
    fig.savefig(output_root / "per_class_average_roc_curve_with_std.png", bbox_inches="tight")
    plt.close(fig)

    roc_curve_records = []
    for record in plot_records:
        for fpr, mean_tpr, std_tpr, lower_tpr, upper_tpr in zip(
            mean_fpr,
            record["mean_tpr"],
            record["std_tpr"],
            record["lower_tpr"],
            record["upper_tpr"],
        ):
            roc_curve_records.append(
                {
                    "class_name": record["class_name"],
                    "fpr": float(fpr),
                    "mean_tpr": float(mean_tpr),
                    "std_tpr": float(std_tpr),
                    "lower_tpr": float(lower_tpr),
                    "upper_tpr": float(upper_tpr),
                    "mean_auc": record["mean_auc"],
                    "std_auc": record["std_auc"],
                    "num_runs": record["num_runs"],
                }
            )
    pd.DataFrame(roc_curve_records).to_csv(
        output_root / "per_class_average_roc_curve_with_std.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(summary_records).to_csv(
        output_root / "per_class_average_roc_auc_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (output_root / "per_class_average_roc_auc_summary.json").write_text(
        json.dumps(summary_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"{run_count_text}: per-class average ROC curves saved.")


def _arm_name():  # v2: build the arm name from the environment variables, so that different arms are written to different folders
    explicit = os.environ.get("NIDS_ARM_NAME")
    if explicit:
        return explicit
    aug = os.environ.get("NIDS_AUGMENTATION", "none")
    parts = ["baseline" if aug == "none" else f"{aug}-{os.environ.get('NIDS_AUG_LEVEL', '1')}"]
    if os.environ.get("NIDS_LOSS", "ce") != "ce":
        parts.append(os.environ["NIDS_LOSS"])
    if os.environ.get("NIDS_FEATURE_PERMUTATION", "0") == "1":
        parts.append("featperm")
    if os.environ.get("NIDS_SPLIT", "stratified") != "stratified":
        parts.append(os.environ["NIDS_SPLIT"])
    if os.environ.get("NIDS_DEDUP", "0") == "1":
        parts.append("dedup")
    if os.environ.get("NIDS_DATASET", "UNSW_NB15") != "UNSW_NB15":
        parts.append(os.environ["NIDS_DATASET"])
    return "_".join(parts)


def summarize_selection_sensitivity(output_root: Path, run_dirs):  # Q10: aggregate the selection-score sensitivity across seeds
    rows = []
    for run_dir in run_dirs:
        path = run_dir / "selection_sensitivity.json"
        if path.exists():
            for rec in json.loads(path.read_text(encoding="utf-8")):
                rows.append({"seed": run_dir.name, **rec})
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(output_root / "selection_sensitivity_all.csv", index=False, encoding="utf-8-sig")
    metric_cols = [c for c in df.columns if c.startswith("test_")]
    agg = df.groupby("weights")[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.to_csv(output_root / "selection_sensitivity_summary.csv", encoding="utf-8-sig")


def main():
    merged_csv = MERGED_UNSW_CSV
    merged_csv.parent.mkdir(parents=True, exist_ok=True)
    num_runs = int(os.environ.get("NIDS_NUM_RUNS", "5"))  # NIDS_NUM_RUNS=10 is recommended for the main comparisons
    if num_runs <= 0:
        raise ValueError("num_runs must be greater than 0.")

    seeds = list(range(1, num_runs + 1))
    output_root = RESULTS_DIR / f"experiments_{_arm_name()}_{num_runs}runs"
    output_root.mkdir(parents=True, exist_ok=True)

    split_random_state = 42
    all_metrics = []
    run_dirs = []

    # v2: pre-processing is done once (independent of the seed) and copied to each seed folder; it involves no fitted statistic
    shared_processed = output_root / "processed_data.npz"
    shared_config = output_root / "task_config.pkl"
    if os.environ.get("NIDS_DATASET", "UNSW_NB15") == "CICIDS2017":
        from preprocessing_cicids2017 import preprocess_cicids2017
        preprocess_cicids2017(os.environ.get("NIDS_CIC_DIR", DEFAULT_CIC_DIR), shared_processed, shared_config)
    else:
        preprocess_and_save(
            data_dir=DATA_DIR,
            processed_data_path=shared_processed,
            merged_csv_path=merged_csv,
            task_config_path=shared_config,
            force_rebuild_merged=False,
            test_size=0.25,
            random_state=split_random_state,
        )

    for seed in seeds:
        run_dir = output_root / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        clear_run_dir(run_dir)
        run_dirs.append(run_dir)

        processed_data = run_dir / "processed_data.npz"
        shutil.copy(shared_processed, processed_data)
        shutil.copy(shared_config, run_dir / "task_config.pkl")

        run_kfold_and_test(processed_data, seed=seed)
        processed_data.unlink()  # save disk space: the data are identical for every seed

        metrics_path = run_dir / "test_metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        all_metrics.append(metrics)

    summary = summarize_metrics(all_metrics)
    (output_root / "summary_mean_std.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_root / "all_test_metrics.json").write_text(json.dumps(all_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_df = pd.DataFrame(all_metrics).sort_values(by="seed").reset_index(drop=True)
    metrics_df.to_csv(output_root / "all_test_metrics.csv", index=False, encoding="utf-8-sig")
    _write_excel(metrics_df, output_root / "all_test_metrics.xlsx", index=False)

    summary_df = pd.DataFrame.from_dict(summary, orient="index").reset_index(names="metric")
    summary_df["mean±std"] = summary_df.apply(
        lambda row: f"{row['mean']:.4f} ± {row['std']:.4f}" if pd.notna(row["mean"]) and pd.notna(row["std"]) else "",
        axis=1,
    )
    summary_df.to_csv(output_root / "summary_mean_std.csv", index=False, encoding="utf-8-sig")
    _write_excel(summary_df, output_root / "summary_mean_std.xlsx", index=False)

    save_average_normalized_confusion_matrix(output_root, run_dirs)
    save_macro_average_roc_across_runs(output_root, run_dirs)
    save_per_class_average_roc_across_runs(output_root, run_dirs)
    summarize_selection_sensitivity(output_root, run_dirs)


if __name__ == "__main__":
    main()


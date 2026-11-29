from __future__ import annotations

from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import pandas as pd
from matplotlib import pyplot as plt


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


def _load_per_class_roc_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if df.empty:
        raise ValueError(f"CSV is empty: {csv_path}")

    required_columns = {
        "class_name",
        "fpr",
        "mean_tpr",
        "std_tpr",
        "lower_tpr",
        "upper_tpr",
        "mean_auc",
        "std_auc",
        "num_runs",
    }
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ValueError(f"CSV is missing required columns: {missing_text}")

    return df


def save_per_class_average_roc_curve_from_csv(csv_path: Path, output_path: Path):
    df = _load_per_class_roc_csv(csv_path)
    bright_colors = [
        "#FF595E",
        "#1982C4",
        "#8AC926",
        "#FFCA3A",
        "#6A4C93",
        "#00BBF9",
        "#F15BB5",
        "#00F5D4",
        "#FB5607",
        "#8338EC",
    ]

    _apply_publication_style()
    fig, ax = plt.subplots(figsize=(9.0, 7.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#6E6E6E", lw=1.5, label="Chance")

    class_names = df["class_name"].drop_duplicates().tolist()
    for index, class_name in enumerate(class_names):
        class_df = df[df["class_name"] == class_name].sort_values("fpr")
        color = bright_colors[index % len(bright_colors)]

        mean_auc = float(class_df["mean_auc"].iloc[0])
        std_auc = float(class_df["std_auc"].iloc[0])

        ax.plot(
            class_df["fpr"],
            class_df["mean_tpr"],
            color=color,
            lw=2.2,
            alpha=0.95,
            label=f"{class_name} (AUC = {mean_auc:.4f} ± {std_auc:.4f})",
        )
        ax.fill_between(
            class_df["fpr"],
            class_df["lower_tpr"],
            class_df["upper_tpr"],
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

    plt.tight_layout(pad=1.0)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("per_class_average_roc_curve_with_std.csv"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("per_class_average_roc_curve_with_std.png"),
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    save_per_class_average_roc_curve_from_csv(args.csv, args.out)
    print(f"ROC figure saved: {args.out.resolve()}")


if __name__ == "__main__":
    main()

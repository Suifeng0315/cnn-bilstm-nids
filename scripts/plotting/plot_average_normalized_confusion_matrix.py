from __future__ import annotations

from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import seaborn as sns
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


def _load_percent_csv(csv_path: Path) -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(csv_path, index_col=0, encoding="utf-8-sig")
    if df.empty:
        raise ValueError(f"CSV is empty: {csv_path}")
    if list(df.index) != list(df.columns):
        raise ValueError("Row and column labels of the CSV differ; please check that it is a square confusion matrix.")
    target_names = [str(name) for name in df.index.tolist()]
    values = df.to_numpy(dtype=np.float64)
    return target_names, values


def save_confusion_matrix_figure_from_percent_csv(
    csv_path: Path,
    output_path: Path,
):
    target_names, percent_values = _load_percent_csv(csv_path)

    if np.nanmax(percent_values) > 1.0 + 1e-9:
        normalized_values = percent_values / 100.0
    else:
        normalized_values = percent_values

    annotation_text = np.vectorize(lambda value: f"{value * 100.0:.1f}%")(normalized_values)

    _apply_publication_style()
    figure_width = max(10, len(target_names) * 0.9)
    figure_height = max(8, len(target_names) * 0.8)
    fig, ax = plt.subplots(figsize=(figure_width, figure_height))
    heatmap = sns.heatmap(
        normalized_values,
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
    cbar.set_ticks(np.linspace(0.0, 1.0, 6))
    cbar.set_ticklabels([f"{tick * 100:.0f}%" for tick in np.linspace(0.0, 1.0, 6)])

    ax.set_title("")
    ax.set_ylabel("True Class", labelpad=10, fontweight="normal")
    ax.set_xlabel("Predicted Class", labelpad=10, fontweight="normal")
    ax.tick_params(axis="x", rotation=35)
    for tick_label in ax.get_xticklabels():
        tick_label.set_horizontalalignment("right")
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout(pad=1.0)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("average_normalized_confusion_matrix_percent.csv"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("average_normalized_confusion_matrix.png"),
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    save_confusion_matrix_figure_from_percent_csv(args.csv, args.out)
    print(f"Confusion matrix figure saved: {args.out.resolve()}")


if __name__ == "__main__":
    main()


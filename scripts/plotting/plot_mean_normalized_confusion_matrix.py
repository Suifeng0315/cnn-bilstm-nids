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


def _load_normalized_confusion_matrix_csv(csv_path: Path) -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(csv_path, index_col=0, encoding="utf-8-sig")
    if df.empty:
        raise ValueError(f"CSV is empty: {csv_path}")
    if list(df.index) != list(df.columns):
        raise ValueError("Row and column labels of the CSV differ; please check that it is a square confusion matrix.")
    target_names = [str(name) for name in df.index.tolist()]
    values = df.to_numpy(dtype=np.float64)
    return target_names, values


def _get_plot_config(class_count: int) -> dict[str, float | int]:
    if class_count == 2:
        return {
            "figure_width": 7.2,
            "figure_height": 6.2,
            "annot_fontsize": 14,
            "tick_fontsize": 14,
            "labelpad": 14,
            "linewidths": 1.1,
            "cbar_shrink": 0.88,
            "tight_layout_pad": 1.2,
            "save_pad_inches": 0.3,
        }
    return {
        "figure_width": max(10, class_count * 0.9),
        "figure_height": max(8, class_count * 0.8),
        "annot_fontsize": 11,
        "tick_fontsize": 11,
        "labelpad": 11,
        "linewidths": 0.8,
        "cbar_shrink": 0.92,
        "tight_layout_pad": 1.0,
        "save_pad_inches": 0.25,
    }


def _update_annotation_colors(heatmap, normalized_values: np.ndarray):
    for text, value in zip(heatmap.texts, normalized_values.flatten(order="C")):
        text.set_color("#FFFFFF" if value >= 0.55 else "#111111")
        text.set_fontweight("semibold" if value >= 0.80 else "normal")


def save_confusion_matrix_figure_from_csv(csv_path: Path, output_path: Path):
    target_names, normalized_values = _load_normalized_confusion_matrix_csv(csv_path)

    if np.nanmax(normalized_values) > 1.0 + 1e-9:
        normalized_values = normalized_values / 100.0

    annotation_text = np.vectorize(lambda value: f"{value * 100.0:.1f}%")(normalized_values)

    _apply_publication_style()
    plot_config = _get_plot_config(len(target_names))
    figure_width = float(plot_config["figure_width"])
    figure_height = float(plot_config["figure_height"])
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
        linewidths=float(plot_config["linewidths"]),
        linecolor="#FFFFFF",
        square=True,
        cbar_kws={"shrink": float(plot_config["cbar_shrink"]), "pad": 0.03},
        annot_kws={"fontsize": float(plot_config["annot_fontsize"]), "color": "#111111"},
    )
    _update_annotation_colors(heatmap, normalized_values)
    cbar = heatmap.collections[0].colorbar
    cbar.set_ticks(np.linspace(0.0, 1.0, 6))
    cbar.set_ticklabels([f"{tick * 100:.0f}%" for tick in np.linspace(0.0, 1.0, 6)])
    cbar.ax.tick_params(labelsize=float(plot_config["tick_fontsize"]))

    ax.set_title("")
    ax.set_ylabel("True Class", labelpad=float(plot_config["labelpad"]), fontweight="normal")
    ax.set_xlabel("Predicted Class", labelpad=float(plot_config["labelpad"]), fontweight="normal")
    ax.tick_params(axis="both", labelsize=float(plot_config["tick_fontsize"]))
    ax.tick_params(axis="x", rotation=0 if len(target_names) == 2 else 35)
    for tick_label in ax.get_xticklabels():
        tick_label.set_horizontalalignment("center" if len(target_names) == 2 else "right")
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout(pad=float(plot_config["tight_layout_pad"]))
    fig.savefig(output_path, bbox_inches="tight", pad_inches=float(plot_config["save_pad_inches"]))
    plt.close(fig)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("mean_normalized_confusion_matrix.csv"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("mean_normalized_confusion_matrix.png"),
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    save_confusion_matrix_figure_from_csv(args.csv, args.out)
    print(f"Confusion matrix figure saved: {args.out.resolve()}")


if __name__ == "__main__":
    main()

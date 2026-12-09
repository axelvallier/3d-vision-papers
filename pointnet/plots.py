"""Figures: training curves (more plots come with the experiments)."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window (works on Kaggle too)
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Validated two-series palette (light surface), plus neutral chart inks.
TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230"
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _style_axis(ax: plt.Axes, title: str, ylabel: str) -> None:
    """Recessive grid and axes, secondary ink for ticks and labels."""
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.set_xlabel("epoch", color=INK_SECONDARY)
    ax.set_ylabel(ylabel, color=INK_SECONDARY)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # whole epochs only
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _plot_pair(ax: plt.Axes, epochs: list[int], train: list[float], val: list[float]) -> None:
    """Draw train and val lines, each named at its right end (identity not by color alone)."""
    for values, color, name in ((train, TRAIN_COLOR, "train"), (val, VAL_COLOR, "val")):
        ax.plot(epochs, values, color=color, linewidth=2, label=name)
        ax.annotate(
            name,
            (epochs[-1], values[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK_SECONDARY,
            fontsize=9,
        )
    ax.legend(frameon=False, labelcolor=INK_SECONDARY, loc="best")


def plot_training_curves(metrics_csv: Path, out_png: Path) -> None:
    """Read a run's metrics.csv and save loss and accuracy curves side by side as a PNG."""
    with open(metrics_csv) as f:
        rows = list(csv.DictReader(f))
    epochs = [int(r["epoch"]) for r in rows]
    col = {
        k: [float(r[k]) for r in rows] for k in ("train_loss", "val_loss", "train_acc", "val_acc")
    }
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4), facecolor="white")
    _plot_pair(ax_loss, epochs, col["train_loss"], col["val_loss"])
    _style_axis(ax_loss, "Loss (cross-entropy)", "loss")
    _plot_pair(
        ax_acc, epochs, [100 * a for a in col["train_acc"]], [100 * a for a in col["val_acc"]]
    )
    _style_axis(ax_acc, "Overall accuracy", "accuracy (%)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

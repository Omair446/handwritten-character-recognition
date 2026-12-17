import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.ticker import PercentFormatter

INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
TRAIN = "#257de0"
VAL = "#f47230"
CRITICAL = "#dc3c3d"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)

STYLE = {
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def plot_history(history, path):
    epochs = [row["epoch"] for row in history]
    panels = (("acc", "Accuracy"), ("loss", "Loss"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, (key, title) in zip(axes, panels, strict=True):
            train = [row[f"train_{key}"] for row in history]
            val = [row[f"val_{key}"] for row in history]
            ax.plot(epochs, train, color=TRAIN, linewidth=2, label="Train (augmented)")
            ax.plot(epochs, val, color=VAL, linewidth=2, label="Validation")
            ax.plot(epochs[-1], val[-1], "o", color=VAL, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
            text = f"{val[-1]:.2%}" if key == "acc" else f"{val[-1]:.3f}"
            ax.annotate(text, (epochs[-1], val[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=INK)
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.set_xlim(1, epochs[-1] + max(1, len(epochs) // 6))
            ax.set_xticks(sorted({1, *range(5, epochs[-1] + 1, 5), epochs[-1]}))
        axes[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axes[0].legend(loc="lower right")
        fig.tight_layout(w_pad=4)
        fig.savefig(path, dpi=200)
        plt.close(fig)


def plot_confusion(matrix, classes, path):
    rates = matrix / matrix.sum(axis=1, keepdims=True)
    with plt.rc_context(STYLE | {"axes.grid": False}):
        fig, ax = plt.subplots(figsize=(10, 9))
        image = ax.imshow(rates, cmap=BLUES, norm=PowerNorm(0.5, vmin=0, vmax=1))
        ticks = np.arange(len(classes))
        ax.set_xticks(ticks, classes, fontsize=7)
        ax.set_yticks(ticks, classes, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for spine in ax.spines.values():
            spine.set_visible(False)
        bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, ticks=[0, 0.05, 0.25, 0.5, 1])
        bar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        bar.ax.tick_params(length=0, colors=MUTED)
        bar.outline.set_visible(False)
        ax.set_title("Confusion matrix on the test set, row-normalized (square-root color scale)")
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)


def plot_worst(entries, path, cols=5):
    rows = int(np.ceil(len(entries) / cols))
    with plt.rc_context(STYLE | {"axes.grid": False}):
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.45), squeeze=False)
        for ax in axes.flat:
            ax.set_axis_off()
        for ax, (image, row) in zip(axes.flat, entries, strict=False):
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set_title(
                f"#{row['rank']}  true {row['true']}, read {row['pred']}\n"
                f"{row['confidence']:.0%} sure, P(true) {row['p_true']:.2%}",
                fontsize=9,
                pad=5,
            )
        fig.suptitle("The 20 worst test predictions, ranked by loss", x=0.01, ha="left", fontsize=12)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)


def confidence_text(score):
    return ">99%" if score >= 0.995 else f"{score:.0%}"


def plot_predictions(samples, mistakes, classes, path, cols=12):
    sections = [
        ("Random test samples: prediction and confidence", samples),
        ("Random mistakes: prediction and true label", mistakes),
    ]
    heights = [int(np.ceil(len(items) / cols)) for _, items in sections]
    with plt.rc_context(STYLE | {"axes.grid": False}):
        fig = plt.figure(figsize=(cols * 0.95, sum(heights) * 1.3 + 0.8), layout="constrained")
        subfigs = fig.subfigures(len(sections), 1, height_ratios=heights)
        for subfig, (title, items), rows in zip(subfigs, sections, heights, strict=True):
            axes = subfig.subplots(rows, cols, squeeze=False)
            for ax in axes.flat:
                ax.set_axis_off()
            for ax, (image, label, pred, score) in zip(axes.flat, items, strict=False):
                ax.imshow(image, cmap="gray", vmin=0, vmax=255)
                if pred == label:
                    ax.set_title(f"{classes[pred]}  {confidence_text(score)}", fontsize=9, pad=4)
                else:
                    ax.set_title(f"{classes[pred]}, true {classes[label]}", fontsize=8, pad=4)
                    ax.text(25.5, 2, "✗", color=CRITICAL, fontsize=10, ha="right", va="top", fontweight="bold")
            subfig.suptitle(title, x=0.01, ha="left", fontsize=11)
        fig.savefig(path, dpi=200)
        plt.close(fig)

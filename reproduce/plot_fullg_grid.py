"""Plot the completed BrickNet and Qwen Full-G regularization grids."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle


MODELS = (("Qwen", "Qwen3 Full-G"), ("BrickNet", "BrickNet Full-G"))
WEIGHT_DECAY = (0.01, 0.05, 0.10)
DROPOUT = (0.05, 0.10, 0.15)
METRICS = (
    ("dfs100_delta_log_odds", "OOD Δ log-odds", "DFS100 · 100 paired held-out works",
     "fullg_ood_delta_log_odds.png", ("#e8f1fa", "#92bde0", "#16477e")),
    ("no_eos_valid", "Independent generation valid length",
     "Mean valid prefix in bricks · 256 generations per configuration · EOS suppressed",
     "fullg_independent_valid_length.png", ("#eaf6f2", "#83bdad", "#126151")),
)
REVIEWED_METRICS = (
    ("repeat100_delta_log_odds", "OOD Δ log-odds", "Reviewed repeated-subassembly test set · 100 paired DFS works",
     "fullg_repeat_ood_delta_log_odds.png", METRICS[0][-1]),
    ("no_eos_valid", "Independent generation valid length",
     "Mean valid prefix in bricks · original 256 generations per configuration · EOS suppressed",
     "fullg_repeat_independent_valid_length.png", METRICS[1][-1]),
)
INK = "#142538"


def read_grid(path, metrics=METRICS):
    expected = {(model, wd, drop) for model, _ in MODELS for wd in WEIGHT_DECAY for drop in DROPOUT}
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key = row["model"], float(row["weight_decay"]), float(row["dropout"])
            if key not in expected or key in rows:
                raise ValueError(f"Unexpected or repeated configuration: {key}")
            if int(row["n"]) != 256 or row["is_probe"].lower() != "false":
                raise ValueError(f"Configuration {key} lacks the full 256-generation evaluation")
            rows[key] = {column: float(row[column]) for column, *_ in metrics}
            if not all(np.isfinite(value) for value in rows[key].values()):
                raise ValueError(f"Nonfinite metric at {key}")
    if missing := expected - rows.keys():
        raise ValueError(f"The grid is incomplete: {sorted(missing)}")
    return rows


def plot(rows, metric, title, subtitle, output, palette):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.55), facecolor="white")
    fig.subplots_adjust(left=.11, right=.93, top=.75, bottom=.19, wspace=.64)
    fig.text(.095, .93, title, fontsize=20, weight="bold", color=INK)
    fig.text(.095, .865, subtitle, fontsize=10.5, color="#47586b")
    cmap = LinearSegmentedColormap.from_list("grid", palette)
    for (model, label), ax in zip(MODELS, axes, strict=True):
        matrix = np.array([[rows[model, wd, drop][metric] for drop in DROPOUT] for wd in WEIGHT_DECAY])
        norm = Normalize(float(matrix.min()), float(matrix.max()))
        im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="equal", interpolation="nearest")
        ax.set_title(label, fontsize=13, weight="bold", color=INK, pad=10)
        ax.set_xlabel("LoRA dropout", color=INK, labelpad=8)
        ax.set_ylabel("AdamW weight decay", color=INK, labelpad=8)
        ax.set_xticks(range(3), [f"{x:.2f}" for x in DROPOUT])
        ax.set_yticks(range(3), [f"{y:.2f}" for y in WEIGHT_DECAY])
        ax.set_xticks(np.arange(4) - .5, minor=True)
        ax.set_yticks(np.arange(4) - .5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1.8)
        ax.tick_params(which="both", length=0, pad=7, colors=INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for row, column in np.ndindex(matrix.shape):
            value = matrix[row, column]
            ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                    fontsize=14, weight="bold", color="white" if norm(value) > .64 else INK)
            if value == matrix.max():
                ax.add_patch(Rectangle((column - .45, row - .45), .90, .90,
                                       linewidth=1.6, edgecolor="white", facecolor="none"))
        scale = fig.colorbar(im, ax=ax, fraction=.055, pad=.07, ticks=np.linspace(matrix.min(), matrix.max(), 4))
        scale.ax.tick_params(labelsize=9, length=3, colors="#47586b")
        scale.outline.set_visible(False)
    fig.text(.095, .045, "Each panel uses its own color scale. A white outline marks the maximum.",
             fontsize=9, color="#47586b")
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reviewed", action="store_true", help="Plot the reviewed repeated-subassembly evaluation")
    args = parser.parse_args()
    metrics = REVIEWED_METRICS if args.reviewed else METRICS
    grid = read_grid(args.csv, metrics)
    args.output.mkdir(parents=True, exist_ok=True)
    for metric, title, subtitle, filename, palette in metrics:
        plot(grid, metric, title, subtitle, args.output / filename, palette)


if __name__ == "__main__":
    main()

"""Draw GRPO reward and validity ablations from local development scores."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(data, output):
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3), layout="constrained")
    count = np.arange(11)
    for beta, color in [(1, "#2768a5"), (2, "#de862d")]:
        axes[0].plot(count, (1 + beta**2) * np.minimum(count, 5) / (beta**2 * 5 + count),
                     label=f"F{beta}", color=color)
        records = data[f"early_f{beta}"]
        for axis, key in [(axes[1], "f1"), (axes[2], "empty_rate")]:
            axis.plot([r["step"] for r in records], [r[key] for r in records],
                      label=f"F{beta} reward", color=color)
    for axis, title in zip(axes, ["Pose reward, target length 5", "Development F1", "Empty completion rate"]):
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("Generated bricks" if axis is axes[0] else "GRPO update")
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
    for suffix in ["pdf", "png"]:
        fig.savefig(output / f"grpo_f1_f2.{suffix}", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3), layout="constrained")
    for name, label in [("lambda0", "0"), ("lambda025", "0.25"), ("lambda05", "0.5"), ("lambda1", "1")]:
        records = data[name]
        for axis, key in zip(axes, ["collision_rate_nonempty", "f1", "success_at_4_percent"]):
            points = [(r["step"], r[key]) for r in records if r.get(key) is not None]
            if points:
                axis.plot(*np.array(points).T, "o-", ms=3, label=f"lambda={label}")
    for axis, title in zip(axes, ["Nonempty completions with collision", "Development F1", "Development Success@4 (%)"]):
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("GRPO update")
        axis.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    for suffix in ["pdf", "png"]:
        fig.savefig(output / f"grpo_validity.{suffix}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text(encoding="utf-8")), args.output)

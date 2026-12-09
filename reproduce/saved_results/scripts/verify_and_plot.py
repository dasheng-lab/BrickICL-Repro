"""Rebuild useful figures whose observations survived the cluster restart."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def plot_sweep(records, *, provenance="archived observations", filename="saved_fullg_sweep"):
    levels = ((0.01, 0.05, 0.10), (0.05, 0.10, 0.15))
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6), layout="constrained")
    palette = plt.get_cmap("Blues").copy()
    palette.set_bad("#edf0f3")
    for row, name in enumerate(("Qwen", "BrickNet")):
        by_setting = {(r["weight_decay"], r["dropout"]): r for r in records if r["model"] == name}
        for col, (field, title) in enumerate((("dfs100_delta_log_odds", "Δ log-odds"), ("no_eos_valid", "NoEOSValid"))):
            ax = axes[row, col]
            values = np.array([[by_setting.get((wd, drop), {}).get(field, np.nan) for drop in levels[1]]
                               for wd in levels[0]])
            ax.imshow(np.ma.masked_invalid(values), cmap=palette, aspect="auto")
            ax.set(title=f"{name} Full-G · {title}", ylabel="AdamW weight decay", xlabel="LoRA dropout")
            ax.set_xticks(range(3), [f"{x:.2f}" for x in levels[1]])
            ax.set_yticks(range(3), [f"{x:.2f}" for x in levels[0]])
            mid = (np.nanmin(values) + np.nanmax(values)) / 2
            for y, wd in enumerate(levels[0]):
                for x, drop in enumerate(levels[1]):
                    current = by_setting.get((wd, drop))
                    if current is None:
                        label, color = "—", "#536374"
                    else:
                        value = current[field]
                        label = f"{value:.2f}" if col == 0 else f"{value:.1f}"
                        if col == 1:
                            label += f"\nn={current['n']}"
                            if current["is_probe"]:
                                label += " probe"
                        color = "white" if value > mid else "#142438"
                    ax.text(x, y, label, ha="center", va="center", color=color)
    fig.suptitle(f"Full-G sweeps · {provenance}", fontweight="bold")
    (ROOT / "figures").mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"{filename}.{suffix}", dpi=170)
    plt.close(fig)


def test_distributions(path):
    pairs = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        by_condition = pairs[row["source_key"]]
        condition = row["condition"]
        if condition in by_condition:
            raise ValueError("duplicate condition in archived DFS inputs")
        by_condition[condition] = (row["k_short"], row["k_long"])
    if len(pairs) != 100 or any(set(conditions) != {"original", "stretched"} for conditions in pairs.values()):
        raise ValueError("expected two conditions for each of the 100 published DFS cases")
    original, stretched = Counter(), Counter()
    for conditions in pairs.values():
        short, long = conditions["original"]
        if conditions["stretched"] != (short, long) or long - short != 4:
            raise ValueError("inconsistent short and long targets in archived DFS inputs")
        original[short] += 1
        stretched[long] += 1
    xs = range(min(original), max(stretched) + 1)
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    ax.bar([x - .19 for x in xs], [original[x] for x in xs], width=.38, label="Original", color="#7b8492")
    ax.bar([x + .19 for x in xs], [stretched[x] for x in xs], width=.38, label="Stretched", color="#2565a2")
    ax.set(xlabel="Bricks to complete", ylabel="Works", xticks=list(xs))
    ax.legend()
    for suffix in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"saved_dfs_target_lengths.{suffix}", dpi=170)
    plt.close(fig)
    return {"works": len(pairs), "records": sum(map(len, pairs.values())),
            "original": dict(sorted(original.items())), "stretched": dict(sorted(stretched.items()))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dfs-inputs", type=Path, required=True)
    args = ap.parse_args()
    sweep = json.loads((ROOT / "data/saved_sweep_metrics.json").read_text(encoding="utf-8"))
    records = sweep["measurements"]
    if len(records) != 8:
        raise ValueError("expected the eight documented sweep settings")
    distributions = test_distributions(args.dfs_inputs)
    plot_sweep(records)
    coverage = json.loads((ROOT / "data/published_only.json").read_text(encoding="utf-8"))
    summary = {
        "source": "saved per-case scores, sampling records and the archived sweep snapshot",
        "dfs_inputs": distributions,
        "sweep_rows": len(records),
        "results_tables": {
            "1": "3 rows recomputed from per-case records",
            "2": "5 rows recomputed from per-case records; frontier GRPO scores still missing",
            "3": "7 rows recomputed from per-case records",
        },
        "published_only": coverage,
        "inference_rerun": False,
    }
    (ROOT / "generated/recovery_coverage.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {distributions['works']} paired works and replotted {len(records)} sweep settings.")


if __name__ == "__main__":
    main()

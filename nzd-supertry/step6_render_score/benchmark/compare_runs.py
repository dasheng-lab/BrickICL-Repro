"""Compare the scores of the same prompts in two benchmark runs, e.g. renders at 64 and at 256 samples.

Prints, per metric, how far the per-prompt scores (best of 8 views, x 100) of run B are from run A, over the
prompts both runs have; then the same shift per variant, to see whether it moves the variants alike.

Usage (repo root):
  python nzd-supertry/step6_render_score/benchmark/compare_runs.py runs/nzd-supertry/render_score runs/nzd-supertry/render_score_spp256
"""

import argparse
import json
from pathlib import Path

import numpy as np

METRICS = (("pe", "PE"), ("siglip2", "SigLIP 2"), ("vqascore", "VQAScore"))
VARIANTS = ("context", "frozen", "plain", "masked", "reference")


def load(run, key):
    return {r["prompt_key"]: 100 * r["max_score"] for r in map(json.loads, open(run / "scores" / f"{key}.jsonl"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    args = ap.parse_args()

    print("| metric | prompts | mean A | mean B | mean of B − A | mean of abs(B − A) | correlation |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for key, label in METRICS:
        a, b = load(args.run_a, key), load(args.run_b, key)
        common = sorted(set(a) & set(b))
        x, y = np.array([a[k] for k in common]), np.array([b[k] for k in common])
        print(f"| {label} | {len(common)} | {x.mean():.2f} | {y.mean():.2f} | {(y - x).mean():+.2f} | {np.abs(y - x).mean():.2f} "
              f"| {np.corrcoef(x, y)[0, 1]:.3f} |")

    print("\n| mean of B − A (standard error) | " + " | ".join(VARIANTS) + " |")
    print("|---|" + "---:|" * len(VARIANTS))
    for key, label in METRICS:
        a, b = load(args.run_a, key), load(args.run_b, key)
        cells = []
        for v in VARIANTS:
            d = np.array([b[k] - a[k] for k in sorted(set(a) & set(b)) if k.split("__")[0] == v])
            cells.append(f"{d.mean():+.2f} ({d.std(ddof=1) / np.sqrt(len(d)):.2f})" if len(d) > 1 else "—")
        print(f"| {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

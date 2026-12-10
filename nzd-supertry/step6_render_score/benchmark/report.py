"""Step 5 of the benchmark: turn the scorers' output into tables (markdown, to stdout).

The scorers write one row per prompt with `max_score`, the best of the 8 views. The official number is the
mean of `max_score` over prompts. Here a prompt is one (variant, test row), so the mean is taken per variant.
Differences between variants are paired by test row; the interval is a bootstrap over val models (the rows
of one model move together). All scores are shown x 100.

`--csv` also writes one line per (test row, variant) with the three scores, without the captions.

Usage (repo root):
  python nzd-supertry/step6_render_score/benchmark/report.py runs/nzd-supertry/render_score \
      --csv nzd-supertry/step6_render_score/benchmark/results/scores_per_model.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from brickicl.eval.report import cluster_ci  # noqa: E402

METRICS = (("pe", "PE"), ("siglip2", "SigLIP 2"), ("vqascore", "VQAScore"))
VARIANTS = ("context", "frozen", "plain", "masked", "reference")
NAMES = {"context": "input only (G \\ M)", "frozen": "frozen PT", "plain": "control", "masked": "masked order",
         "reference": "ground truth"}
DIFFS = (("masked", "plain"), ("masked", "frozen"), ("plain", "frozen"), ("masked", "context"), ("reference", "masked"))
SUBSETS = (
    ("all rows", lambda r: True),
    ("off-path attachment (jump)", lambda r: r["jump"]),
    ("anchor on the current path (no jump)", lambda r: not r["jump"]),
    ("M is at least 20% of the model", lambda r: r["k"] / (r["k"] + r["n_prefix"]) >= 0.2),
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="reads prompts.jsonl and scores/<metric>.jsonl")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--csv", type=Path, help="also write the per-model scores here")
    args = ap.parse_args()

    meta = {}  # case -> row metadata
    for r in map(json.loads, open(args.out / "prompts.jsonl")):
        meta.setdefault(r["case"], r)
    scores = {}  # metric -> variant -> case -> max over views
    for key, _ in METRICS:
        path = args.out / "scores" / f"{key}.jsonl"
        if not path.exists():
            continue
        scores[key] = {}
        for r in map(json.loads, open(path)):
            variant, case = r["prompt_key"].split("__")
            scores[key].setdefault(variant, {})[case] = 100 * r["max_score"]
    cases = sorted(meta)
    variants = [v for v in VARIANTS if all(v in s for s in scores.values())]
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case", "val_model", "k", "n_prefix", "jump", "variant", *(key for key, _ in METRICS if key in scores)])
            for c in cases:
                m = meta[c]
                for v in variants:
                    w.writerow([c, m["source"], m["k"], m["n_prefix"], int(m["jump"]), v,
                                *(f"{scores[key][v][c]:.2f}" for key, _ in METRICS if key in scores)])
    print(f"{len(cases)} test rows from {len({meta[c]['source'] for c in cases})} val models; "
          f"each number is the mean over rows of the best of 8 views, x 100.\n")

    for title, keep in SUBSETS:
        sub = [c for c in cases if keep(meta[c])]
        if not sub:
            continue
        src = [meta[c]["source"] for c in sub]
        print(f"### {title}: {len(sub)} rows, {len(set(src))} models\n")
        print("| metric | " + " | ".join(NAMES[v] for v in variants) + " |")
        print("|---|" + "---:|" * len(variants))
        for key, label in METRICS:
            if key in scores:
                print(f"| {label} | " + " | ".join(f"{np.mean([scores[key][v][c] for c in sub]):.2f}" for v in variants) + " |")
        diffs = [(a, b) for a, b in DIFFS if a in variants and b in variants]
        print("\n| paired difference [95% CI] | " + " | ".join(f"{NAMES[a]} − {NAMES[b]}" for a, b in diffs) + " |")
        print("|---|" + "---:|" * len(diffs))
        for key, label in METRICS:
            if key not in scores:
                continue
            cells = []
            for a, b in diffs:
                d = np.array([scores[key][a][c] - scores[key][b][c] for c in sub])
                lo, hi = cluster_ci(d, src, reps=args.reps)
                cells.append(f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
            print(f"| {label} | " + " | ".join(cells) + " |")
        print()


if __name__ == "__main__":
    main()

"""Checks on the benchmark scores (markdown, to stdout): does the pipeline behave, and what can the scores tell apart?

  1. Noise floor. Two prompts with the same geometry (a completion that reproduces M exactly vs the ground
     truth; a completion that added nothing vs the input) should score the same. How far apart are they?
  2. Scores by outcome. Rows split by what the model's first sample did in step 5 (M exact / some parts of M
     placed / none placed): where does a completion gain over the input alone, and how much is there to gain?
  3. Framing. The renderer frames each model by its bounding box, so a part placed far away shrinks the
     model in the image. Score change against the size of the completed model relative to the ground truth.

All scores are the best of 8 views, x 100.

Usage (repo root):
  python nzd-supertry/step6_render_score/benchmark/check_scores.py runs/nzd-supertry/eval_v2 runs/nzd-supertry/render_score
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.assemble import MODELS, case_id  # noqa: E402

METRICS = (("pe", "PE"), ("siglip2", "SigLIP 2"), ("vqascore", "VQAScore"))
NAMES = {"frozen": "frozen PT", "plain": "control", "masked": "masked order"}


def diagonal(path):
    """(bounding-box diagonal of the part origins, number of parts) of an LDraw file."""
    pts = np.array([[float(x) for x in t[2:5]] for t in map(str.split, open(path)) if t and t[0] == "1"])
    return (float(np.linalg.norm(pts.max(0) - pts.min(0))) if len(pts) > 1 else 0.0), len(pts)


def row(label, n, values):
    return f"| {label} | {n} | " + " | ".join(values) + " |"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir", type=Path, help="step 5 output: <model>.jsonl")
    ap.add_argument("out", type=Path, help="benchmark working directory: prompts.jsonl, scores/, ldr/")
    args = ap.parse_args()

    cases = sorted({r["case"] for r in map(json.loads, open(args.out / "prompts.jsonl"))})
    score = {}  # metric -> variant -> case
    for key, _ in METRICS:
        score[key] = {}
        for r in map(json.loads, open(args.out / "scores" / f"{key}.jsonl")):
            variant, case = r["prompt_key"].split("__")
            score[key].setdefault(variant, {})[case] = 100 * r["max_score"]
    first = {}  # model -> case -> first sample of step 5
    for m in MODELS:
        first[m] = {case_id(r["pair"]): r["samples"][0] for r in map(json.loads, open(args.eval_dir / f"{m}.jsonl"))}
    size = {v: {c: diagonal(args.out / "ldr" / f"{v}__{c}.ldr") for c in cases} for v in ("context", "reference", *MODELS)}

    def mean(key, a, b, sub, absolute=False):
        d = np.array([score[key][a][c] - score[key][b][c] for c in sub])
        return f"{np.abs(d).mean():.2f}" if absolute else f"{d.mean():+.2f}"

    head = " | ".join(label for _, label in METRICS)
    rule = "|---|---:|" + "---:|" * len(METRICS)

    print(f"{len(cases)} test rows, first sample of each model.\n")
    print("### 1. Noise floor: mean absolute score difference between two prompts with the same geometry\n")
    print(f"| pair | rows | {head} |\n{rule}")
    for m in MODELS:
        sub = [c for c in cases if first[m][c]["exact"]]
        print(row(f"{NAMES[m]}, M exact vs ground truth", len(sub), [mean(k, "reference", m, sub, True) for k, _ in METRICS]))
    for m in MODELS:
        sub = [c for c in cases if size[m][c][1] == size["context"][c][1]]
        print(row(f"{NAMES[m]}, nothing added vs input only", len(sub), [mean(k, m, "context", sub, True) for k, _ in METRICS]))

    print("\n### 2. Completion − input only, by the outcome of the first sample "
          "(in brackets: ground truth − input only on the same rows)\n")
    print(f"| model, outcome | rows | {head} |\n{rule}")
    outcomes = (("M exact", lambda s: s["exact"]), ("some of M placed", lambda s: not s["exact"] and s["placed"] > 0),
                ("none of M placed", lambda s: s["placed"] == 0))
    for m in MODELS:
        for label, keep in outcomes:
            sub = [c for c in cases if keep(first[m][c])]
            print(row(f"{NAMES[m]}, {label}", len(sub),
                      [f"{mean(k, m, 'context', sub)} ({mean(k, 'reference', 'context', sub)})" for k, _ in METRICS]))

    print("\n### 3. Completion − input only, by the size of the completed model relative to the ground truth "
          "(bounding-box diagonal)\n")
    print(f"| model, size ratio | rows | {head} |\n{rule}")
    bins = (("up to 1.05", 0, 1.05), ("1.05 to 1.5", 1.05, 1.5), ("above 1.5", 1.5, np.inf))
    for m in MODELS:
        ratio = {c: size[m][c][0] / max(size["reference"][c][0], 1e-6) for c in cases}
        for label, lo, hi in bins:
            sub = [c for c in cases if lo < ratio[c] <= hi]
            if sub:
                print(row(f"{NAMES[m]}, {label}", len(sub), [mean(k, m, "context", sub) for k, _ in METRICS]))


if __name__ == "__main__":
    main()

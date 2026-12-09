"""Compare the models' unconditional generations (markdown, to stdout).

Reads <out>/<model>.<tag>.scored.jsonl written by run_generation.sh, the output of `bricknet score`.

  ns, as   BrickNet's Table 2 protocol (100 parts forced):
             connectivity  parts placed before the first action that does not parse
             collision     parts placed before the first action that does not parse or collides
           both out of 100; higher is better. Also the share of samples with no such action at all.
  free     samples that stop on their own: how many parts they have, and how many are fully valid.

Each cell is mean ± standard error over samples. "vs frozen" is the difference of means with a 95% interval
(normal approximation, independent samples).

Usage (repo root):
  python nzd-supertry/step9_generation/summarize.py runs/nzd-supertry/generation
"""

import argparse
import json
from pathlib import Path

import numpy as np

MODELS = ("frozen", "plain", "masked", "sunshq", "sunshq_fullg")
NAMES = {"frozen": "frozen PT", "plain": "control", "masked": "masked order", "sunshq": "teammate, M only",
         "sunshq_fullg": "teammate, full G"}
PAPER = {"ns": (94.1, 16.0), "as": (45.0, 11.0)}   # BrickNet Table 2, 0.6B, graph representation


def load(path):
    rows = [json.loads(line) for line in open(path)]
    conn = np.array([r["n_actions"] if r["invalid"] is None else r["invalid"] for r in rows], float)
    coll = np.array([min([c] + (r["collisions"] or [])) for c, r in zip(conn, rows)], float)
    clean = np.array([r["invalid"] is None and not r["collisions"] for r in rows], float)
    parts = np.array([r["n_actions"] for r in rows], float)
    return {"connectivity": conn, "collision": coll, "clean": 100 * clean, "parts": parts, "parses": 100 * np.array([r["invalid"] is None for r in rows], float)}


def cell(x):
    return f"{x.mean():.1f} ± {x.std(ddof=1) / np.sqrt(len(x)):.1f}"


def diff(x, base):
    d = x.mean() - base.mean()
    se = np.sqrt(x.var(ddof=1) / len(x) + base.var(ddof=1) / len(base))
    return f"{d:+.1f} [{d - 1.96 * se:+.1f}, {d + 1.96 * se:+.1f}]"


def table(out, tag, metrics):
    data = {m: load(out / f"{m}.{tag}.scored.jsonl") for m in MODELS if (out / f"{m}.{tag}.scored.jsonl").exists()}
    if not data:
        return
    print("| metric | " + " | ".join(f"{NAMES[m]} (n={len(data[m]['parts'])})" for m in data) + " | "
          + " | ".join(f"{NAMES[m]} vs frozen" for m in data if m != "frozen") + " |")
    print("|---|" + "---:|" * (2 * len(data) - 1))
    for key, label in metrics:
        print(f"| {label} | " + " | ".join(cell(data[m][key]) for m in data) + " | "
              + " | ".join(diff(data[m][key], data["frozen"][key]) for m in data if m != "frozen") + " |")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    for tag, title in (("ns", "nucleus sampling"), ("as", "ancestral sampling")):
        print(f"### Table 2 protocol, {title} (paper, 0.6B: connectivity {PAPER[tag][0]}, collision {PAPER[tag][1]})\n")
        table(args.out, tag, (("connectivity", "connectivity (of 100)"), ("collision", "collision (of 100)"),
                              ("clean", "samples with 100 valid parts, %")))
    print("### Samples that stop on their own (nucleus)\n")
    table(args.out, "free", (("parts", "parts written"), ("parses", "every action parses, %"), ("clean", "parses and nothing collides, %")))


if __name__ == "__main__":
    main()

"""Compare the arms of a round with their starting model on val. (CPU only)

Inputs (all from the same scripts and protocols as nzd-supertry, so the start model's files are reused as they are):
  forced   step5_eval/eval_completion.py on eval_v2/test.jsonl: 8 samples, length forced to |M|
  free     step11 eval_free.py on eval_shared/{val, repeat, longleg}: 4 samples, the model's own stop
  scratch  official generate.py, free stop, scored by step4_sample/score_generation.py (or bricknet score)
  logodds  step5_eval/eval_completion.py --n 0 on step 11's long-leg pairs: ΔL = logit P(A1|C1) − logit P(A0|C0)

Cells: mean, and for the arms the difference from the start with a 95% bootstrap interval that resamples val
models (rows are paired by test item). pass@8 next to pass@1 shows whether gains come from a sharper distribution
(pass@1 up, pass@8 down) or from more right answers.

Usage (from ~/RL):
  python step7_eval/report.py --round runs/r1 --arms control rft_exact rft_threshold > runs/r1/eval/report.md
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import rewards  # noqa: E402
from common.files import read_jsonl  # noqa: E402

NZD = Path(os.environ.get("NZD_RUNS", "/home/nzd0420/brickICL/runs/nzd-supertry"))
SETS = ("val", "repeat", "longleg")


def boot_diff(a, b, groups, reps=2000, seed=0):
    """95% interval of mean(a - b), resampling groups (val models)."""
    d = np.asarray(a) - np.asarray(b)
    by = defaultdict(list)
    for x, g in zip(d, groups):
        by[g].append(x)
    sums = np.array([sum(v) for v in by.values()])
    cnts = np.array([len(v) for v in by.values()])
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(sums), size=(reps, len(sums)))
    vals = sums[idx].sum(1) / cnts[idx].sum(1)
    return d.mean(), *np.percentile(vals, [2.5, 97.5])


FORCED = {
    "exact (pass@1)": lambda r: np.mean([s["exact"] for s in r["samples"]]),
    "exact (pass@8)": lambda r: float(any(s["exact"] for s in r["samples"])),
    "first part right": lambda r: np.mean([s["first_ok"] for s in r["samples"]]),
    "parts placed right": lambda r: np.mean([s["placed"] for s in r["samples"]]) / r["k"],
}
FREE = {
    "Pose F1": lambda r: np.mean([rewards.pose_f1(s, r["k"]) for s in r["samples"]]),
    "reward (F1, 0 if no parse)": lambda r: np.mean([rewards.pose_f1(s, r["k"]) if rewards.parses(s) else 0.0
                                                     for s in r["samples"]]),
    "whole-work parse rate": lambda r: np.mean([rewards.parses(s) for s in r["samples"]]),
    "n_p / n_t": lambda r: np.mean([s["n_generated"] for s in r["samples"]]) / r["k"],
    "hit the token cap": lambda r: np.mean([not s["eos"] for s in r["samples"]]),
}


def table(title, files, metrics, subsets):
    """files: {model: path}; the first model is the reference."""
    data = {m: {r["pair"]: r for r in read_jsonl(p)} for m, p in files.items() if p and Path(p).exists()}
    if not data:
        return
    names = list(data)
    ref = names[0]
    print(f"\n### {title}\n")
    print("| rows | metric | " + " | ".join(names) + " | " + " | ".join(f"{m} − {ref}" for m in names[1:]) + " |")
    print("|---|---|" + "---:|" * (2 * len(names) - 1))
    for sub, keep in subsets.items():
        pairs = [p for p, r in data[ref].items() if keep(r) and all(p in data[m] for m in names)]
        if not pairs:
            continue
        groups = [data[ref][p]["source"] for p in pairs]
        for mn, f in metrics.items():
            vals = {m: [f(data[m][p]) for p in pairs] for m in names}
            cells = [f"{np.mean(vals[m]):.3f}" for m in names]
            for m in names[1:]:
                d, lo, hi = boot_diff(vals[m], vals[ref], groups)
                cells.append(f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            print(f"| {sub} ({len(pairs)}) | {mn} | " + " | ".join(cells) + " |")


def scratch_table(files):
    rows = {}
    for m, p in files.items():
        if not p or not Path(p).exists():
            continue
        g = read_jsonl(p)
        if "collision_free_len" not in g[0]:  # bricknet score output: convert
            for r in g:
                valid = r["n_actions"] if r["invalid"] is None else r["invalid"]
                r["parses"] = r["invalid"] is None
                r["valid_len"] = valid
                r["collision_free_len"] = None if r["collisions"] is None else min([valid] + r["collisions"])
        rows[m] = g
    if not rows:
        return
    print("\n### From scratch (free stop)\n")
    print("| model | samples | parse rate | valid length | collision-free length |\n|---|---:|---:|---:|---:|")
    for m, g in rows.items():
        cf = [min(r["collision_free_len"] or 0, rewards.MAX_PARTS) for r in g]
        vl = [min(r["valid_len"], rewards.MAX_PARTS) for r in g]
        print(f"| {m} | {len(g)} | {np.mean([r['parses'] for r in g]):.3f} | {np.mean(vl):.1f} | {np.mean(cf):.1f} |")


def log_odds_table(files, pairs_path):
    """ΔL = logit P(A1 | C1) − logit P(A0 | C0) per held-out leg, each logit averaged over its walks (as step 11)."""
    pairs = read_jsonl(pairs_path) if Path(pairs_path).exists() else []
    info = {r["pair"]: r for r in pairs}
    per = {}  # model -> case -> (ΔL, logit1, logit0)
    for m, p in files.items():
        if not p or not Path(p).exists():
            continue
        logit = defaultdict(lambda: defaultdict(list))
        for r in read_jsonl(p):
            lp = r["lp_target"] + r["lp_eos"]
            i = info[r["pair"]]
            logit[i["case"]][i["condition"]].append(lp - np.log1p(-np.exp(lp)))
        per[m] = {c: (np.mean(v["stretched"]) - np.mean(v["original"]), np.mean(v["stretched"]), np.mean(v["original"]))
                  for c, v in logit.items() if v["stretched"] and v["original"]}
    if not per:
        return
    names = list(per)
    ref = names[0]
    cases = sorted(set.intersection(*(set(v) for v in per.values())))
    groups = [c.split(":")[0] for c in cases]
    print(f"\n### Log odds ratio ΔL, long-leg pairs of step 11 ({len(cases)} held-out legs, {len(set(groups))} val models)\n")
    print("ΔL > 0: a stretched reference raises the model's preference for the stretched leg. "
          "A gain in both logits with no gain in ΔL means the arm likes the target more regardless of the reference.\n")
    print("| quantity | " + " | ".join(names) + " | " + " | ".join(f"{m} − {ref}" for m in names[1:]) + " |")
    print("|---|" + "---:|" * (2 * len(names) - 1))
    for label, k in (("ΔL", 0), ("logit P(A1 | C1), reference stretched", 1), ("logit P(A0 | C0), reference as in data", 2)):
        vals = {m: [per[m][c][k] for c in cases] for m in names}
        cells = [f"{np.mean(vals[m]):+.2f}" for m in names]
        for m in names[1:]:
            d, lo, hi = boot_diff(vals[m], vals[ref], groups)
            cells.append(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        print(f"| {label} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", required=True, help="runs/<round>")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--start-name", default="masked", help="the start model's name in the nzd-supertry runs")
    args = ap.parse_args()
    ev = Path(args.round) / "eval" / "val"
    print(f"# {args.round}: arms against the start model ({args.start_name})")
    for arm in args.arms:
        best = Path(args.round) / "eval" / "dev" / arm / "best.json"
        if best.exists():
            print(f"- {arm}: checkpoint {json.loads(best.read_text())['best']['step']} (dev reward)")
    subsets = {"all": lambda r: True, "jump": lambda r: r.get("jump"), "no jump": lambda r: not r.get("jump")}
    table("Completion, length forced to |M|, 8 samples (eval_v2 test)",
          {args.start_name: NZD / "eval_v2" / f"{args.start_name}.jsonl"} | {a: ev / "forced" / f"{a}.jsonl" for a in args.arms},
          FORCED, subsets)
    for s in SETS:
        table(f"Completion, the model's own stop, 4 samples ({s})",
              {args.start_name: NZD / "report_metrics" / "completion" / s / f"{args.start_name}.jsonl"}
              | {a: ev / "free" / s / f"{a}.jsonl" for a in args.arms},
              FREE, subsets if s == "val" else {"all": lambda r: True})
    log_odds_table({args.start_name: NZD / "report_metrics" / "logodds" / f"{args.start_name}.jsonl"}
                   | {a: ev / "logodds" / f"{a}.jsonl" for a in args.arms},
                   NZD / "report_metrics" / "logodds" / "pairs.jsonl")
    scratch_table({args.start_name: NZD / "generation" / f"{args.start_name}.free.scored.jsonl"}
                  | {a: ev / "scratch" / f"{a}.scored.jsonl" for a in args.arms})


if __name__ == "__main__":
    main()

"""What the samples of training prompts would give RFT, DPO and GRPO: the go / no-go numbers of step 3. (CPU only)

Reads the shard files of step4_sample/sample_shard.py (and the scored from-scratch samples, if any) and writes a
markdown report to stdout and the numbers to --json. Per group of prompts (all, jump, no jump, |M| bins):

  pass@1 exact / pass@n exact   mean over samples / any sample of the prompt is exactly M
  mean F1, best-of-n F1         Pose F1 (colour ignored), parse failures count 0
  reward varies                 the n rewards of a prompt are not all equal (GRPO's usable groups)
  best F1 >= t                  prompts that would give RFT at least one sample at threshold t
  verbatim                      of the exact samples, the share whose text equals the reference M word for word
  distinct exact                distinct exact texts per prompt with any exact sample
  stopped / hit cap / n_p/n_t   the model's own stop
and the decision table of the README (thresholds are arguments).

Usage (from ~/RL): python step3_pilot/pilot_stats.py runs/pilot --json runs/pilot/stats.json > runs/pilot/report.md
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.files import read_jsonl  # noqa: E402

THRESHOLDS = (0.5, 0.8, 1.0)


def norm(text):
    return text.rstrip("\n")


def group_stats(rows):
    if not rows:
        return None
    f1 = [np.array([s["reward"] for s in r["samples"]]) for r in rows]
    ex = [np.array([s["exact"] for s in r["samples"]], dtype=bool) for r in rows]
    exact_texts = [[norm(s["text"]) for s in r["samples"] if s["exact"]] for r in rows]
    verbatim = [t == norm(r["target"]) for r, ts in zip(rows, exact_texts) for t in ts]
    with_exact = [ts for ts in exact_texts if ts]
    out = {
        "prompts": len(rows),
        "pass@1 exact": float(np.mean([e.mean() for e in ex])),
        "pass@n exact": float(np.mean([e.any() for e in ex])),
        "mean F1": float(np.mean([v.mean() for v in f1])),
        "best-of-n F1": float(np.mean([v.max() for v in f1])),
        "reward varies": float(np.mean([v.std() > 0 for v in f1])),
        "exact varies": float(np.mean([0 < e.sum() < len(e) for e in ex])),
        "verbatim": float(np.mean(verbatim)) if verbatim else None,
        "distinct exact": float(np.mean([len(set(ts)) for ts in with_exact])) if with_exact else None,
        "stopped": float(np.mean([s["eos"] for r in rows for s in r["samples"]])),
        "parses": float(np.mean([s["parses"] for r in rows for s in r["samples"]])),
        "n_p/n_t": float(np.mean([np.mean([s["n_generated"] for s in r["samples"]]) / r["k"] for r in rows])),
    }
    for t in THRESHOLDS:
        out[f"best F1 >= {t}"] = float(np.mean([v.max() >= t for v in f1]))
        out[f"samples F1 >= {t}"] = float(np.mean([(v >= t).mean() for v in f1]))
    return out


RATIOS = {"distinct exact", "n_p/n_t", "mean F1", "best-of-n F1", "mean reward_frac", "mean reward_len",
          "parts of those (mean)"}


def fmt(v, key=None):
    if v is None:
        return "–"
    if key in RATIOS or not isinstance(v, float):
        return f"{v:.3f}" if isinstance(v, float) else str(v)
    return f"{100 * v:.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="directory with completion/shard_*.jsonl and generation/scored.jsonl")
    ap.add_argument("--json", default=None)
    ap.add_argument("--min-jump-useful", type=float, default=0.10, help="jump prompts with best F1 >= 0.8")
    ap.add_argument("--min-varies", type=float, default=0.30, help="prompts whose rewards differ")
    ap.add_argument("--max-verbatim", type=float, default=0.95, help="exact samples equal to the reference text")
    args = ap.parse_args()
    run = Path(args.run)
    rows = [r for f in sorted((run / "completion").glob("shard_*.jsonl")) for r in read_jsonl(f)]
    timing = [json.loads(f.read_text()) for f in sorted((run / "completion").glob("shard_*.done"))]
    groups = {"all": rows, "jump": [r for r in rows if r["jump"]], "no jump": [r for r in rows if not r["jump"]]}
    for lo, hi in ((1, 2), (3, 5), (6, 10), (11, 20)):
        groups[f"|M| {lo}-{hi}"] = [r for r in rows if lo <= r["k"] <= hi]
    stats = {g: group_stats(rs) for g, rs in groups.items()}

    n = len(rows[0]["samples"]) if rows else 0
    print(f"# Pilot: {len(rows)} training prompts x {n} samples ({run})\n")
    if timing:
        s = sum(t["samples"] for t in timing) / max(sum(t["sample_s"] for t in timing), 1e-9)
        print(f"Sampling speed: {s:.2f} samples/s on {timing[0]['device']} "
              f"({sum(t['sample_s'] for t in timing) / 3600:.2f} h for {sum(t['samples'] for t in timing)} samples).\n")
    keys = [k for k in next(v for v in stats.values() if v) if k != "prompts"]
    print("| prompts | n | " + " | ".join(keys) + " |")
    print("|---|---:|" + "---:|" * len(keys))
    for g, st in stats.items():
        if st:
            print(f"| {g} | {st['prompts']} | " + " | ".join(fmt(st[k], k) for k in keys) + " |")

    gen_file = run / "generation" / "scored.jsonl"
    gen = None
    if gen_file.exists():
        g = read_jsonl(gen_file)
        usable = [r for r in g if r["within_cap"] and r["parses"] and r["reward_frac"] == 1.0]
        gen = {
            "samples": len(g),
            "within 100 parts": float(np.mean([r["within_cap"] for r in g])),
            "parses": float(np.mean([r["parses"] for r in g])),
            "mean reward_frac": float(np.mean([r["reward_frac"] for r in g])),
            "mean reward_len": float(np.mean([r["reward_len"] for r in g])),
            "clean, parsed, within cap": len(usable) / len(g),
            "parts of those (mean)": float(np.mean([r["parts_written"] for r in usable])) if usable else None,
            "collision-free length p10/p50/p90": [float(x) for x in np.percentile(
                [r["collision_free_len"] or 0 for r in g], [10, 50, 90])],
        }
        print("\n## From scratch\n")
        for k, v in gen.items():
            print(f"- {k}: {fmt(v, k)}")

    print("\n## Decisions (README, step 3)\n")
    j, a = stats.get("jump"), stats.get("all")
    checks = []
    if j:
        checks.append(("jump prompts with a sample of F1 >= 0.8", j["best F1 >= 0.8"], args.min_jump_useful,
                       "raise N, or add first-part credit to the completion reward"))
    if a:
        checks.append(("prompts whose rewards differ", a["reward varies"], args.min_varies,
                       "same; must be fixed before GRPO"))
        if a["verbatim"] is not None:
            checks.append(("exact samples NOT verbatim", 1 - a["verbatim"], 1 - args.max_verbatim,
                           "RFT mostly re-trains easy prompts; go to DPO directly"))
    print("| check | value | needed | if not |")
    print("|---|---:|---:|---|")
    for name, v, need, fix in checks:
        print(f"| {name} | {fmt(v)} | ≥ {fmt(need)} | {'ok' if v >= need else fix} |")

    if args.json:
        Path(args.json).write_text(json.dumps({"completion": stats, "generation": gen, "timing": timing}, indent=1))


if __name__ == "__main__":
    main()

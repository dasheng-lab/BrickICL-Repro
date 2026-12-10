"""Preference pairs for DPO from the same step 4 samples. (CPU only)

For every prompt: chosen = a distinct completion with reward >= --min-chosen that parses; rejected = a distinct
completion whose reward is at least --margin lower. Up to --per-prompt pairs per prompt, pairing the best chosen
texts with the worst rejected ones. Both share the prompt (ground truth G \\ M), so the DPO loss is on the
completion tokens only (plus EOS).

Usage (from ~/RL):
  python step5_data/build_dpo.py --samples runs/r1/samples --out runs/r1/data/dpo
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.files import read_jsonl, write_jsonl, write_run_config  # noqa: E402


def nl(text):
    return text if text.endswith("\n") else text + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="output directory: pairs.jsonl, stats.json")
    ap.add_argument("--min-chosen", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--per-prompt", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    pairs, stats = [], Counter()
    for d in args.samples:
        for f in sorted((Path(d) / "completion").glob("shard_*.jsonl")):
            for r in read_jsonl(f):
                stats["prompts"] += 1
                best = {}
                for s in r["samples"]:
                    t = nl(s["text"])
                    best[t] = max(best.get(t, -1.0), s["reward"] if s["parses"] else 0.0)
                ranked = sorted(best.items(), key=lambda x: -x[1])
                chosen = [(t, v) for t, v in ranked if v >= args.min_chosen]
                made = 0
                for ct, cv in chosen:
                    for rt, rv in reversed(ranked):
                        if made == args.per_prompt or cv - rv < args.margin:
                            break
                        pairs.append({"pair": r["pair"], "source": r["source"], "k": r["k"], "jump": r["jump"],
                                      "prompt": r["prefix"], "chosen": ct, "rejected": rt,
                                      "r_chosen": cv, "r_rejected": rv})
                        made += 1
                        ranked = [x for x in ranked if x[0] != rt]  # each rejected text used once
                stats["prompts with a pair"] += made > 0
    rng = np.random.default_rng(args.seed)
    pairs = [pairs[i] for i in rng.permutation(len(pairs))]
    out = Path(args.out)
    write_jsonl(out / "pairs.jsonl", pairs)
    summary = dict(stats) | {
        "pairs": len(pairs),
        "mean margin": float(np.mean([p["r_chosen"] - p["r_rejected"] for p in pairs])) if pairs else None,
        "chosen exact-ish (r = 1)": float(np.mean([p["r_chosen"] == 1.0 for p in pairs])) if pairs else None,
        "jump share": float(np.mean([p["jump"] for p in pairs])) if pairs else None,
    }
    (out / "stats.json").write_text(json.dumps(summary, indent=1))
    write_run_config(out, args)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

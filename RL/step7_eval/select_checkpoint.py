"""Pick an arm's checkpoint by the dev completion test (never val). (CPU only)

Input: <dir>/step-<s>.jsonl, step 11 eval_free.py outputs of the dev test, one per checkpoint. Score = mean over
prompts of the mean reward of their samples (Pose F1, colour ignored, parse failures 0), the RFT reward itself.
Ties go to the later step. Writes <dir>/best.json and prints the table.
--beta / --fail score with GRPO v2's reward instead (F-beta, `fail` for a text that does not parse); the F1
reward is always printed next to it.

Usage (from ~/RL): python step7_eval/select_checkpoint.py runs/r1/eval/dev/rft_exact
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import rewards  # noqa: E402
from common.files import read_jsonl  # noqa: E402


def reward(s, k, beta=1.0, fail=0.0):
    return rewards.f_beta(s, k, beta) if rewards.parses(s) else fail


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--fail", type=float, default=0.0)
    args = ap.parse_args()
    table = []
    for f in sorted(Path(args.dir).glob("step-*.jsonl"), key=lambda p: int(p.stem.split("-")[1])):
        rows = read_jsonl(f)
        r = [np.mean([reward(s, row["k"], args.beta, args.fail) for s in row["samples"]]) for row in rows]
        f1 = [np.mean([reward(s, row["k"]) for s in row["samples"]]) for row in rows]
        jump = [x for x, row in zip(r, rows) if row.get("jump")]
        table.append({"step": int(f.stem.split("-")[1]), "rows": len(rows), "reward": float(np.mean(r)),
                      "reward_f1": float(np.mean(f1)), "reward, jump": float(np.mean(jump)) if jump else None})
    if not table:
        sys.exit(f"no step-*.jsonl in {args.dir}")
    best = max(table, key=lambda t: (t["reward"], t["step"]))
    print("| step | rows | dev reward | dev reward, jump | dev F1 reward |\n|---:|---:|---:|---:|---:|")
    for t in table:
        mark = " **best**" if t is best else ""
        print(f"| {t['step']}{mark} | {t['rows']} | {t['reward']:.4f} | {t['reward, jump'] or 0:.4f} "
              f"| {t['reward_f1']:.4f} |")
    (Path(args.dir) / "best.json").write_text(json.dumps({"best": best, "table": table}, indent=1))


if __name__ == "__main__":
    main()

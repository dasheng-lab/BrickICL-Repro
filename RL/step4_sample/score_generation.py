"""Score from-scratch samples of the official generate.py with common.rewards.generation. (CPU only)

Input rows carry "text" (generate.py output, free stop, at most 4,096 new tokens). Adds n_actions, valid_len,
collision_free_len, parses, collider_missing, reward_frac, reward_len (on the text cut at 100 parts), parts_written
and within_cap (at most 100 parts). 100 parts take well under 4,096 tokens, so a sample within the cap ended at the
model's own EOS; step 5 trains only on such samples, so that the EOS appended in training is the model's own.

Usage: python step4_sample/score_generation.py raw.jsonl scored.jsonl [--workers 8]
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import rewards  # noqa: E402
from common.files import read_jsonl, write_jsonl  # noqa: E402


def score(row):
    text = row["text"]
    lines = text.rstrip("\n").split("\n")
    parts_written = (len(lines) + 1) // 2
    return row | rewards.generation(text) | {"parts_written": parts_written,
                                             "within_cap": parts_written <= rewards.MAX_PARTS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = read_jsonl(args.input)
    with Pool(args.workers) as p:
        rows = p.map(score, rows, chunksize=4)
    write_jsonl(args.output, rows)
    n = len(rows)
    print(f"{n} samples -> {args.output}; parse {sum(r['parses'] for r in rows) / n:.1%}, "
          f"within {rewards.MAX_PARTS} parts {sum(r['within_cap'] for r in rows) / n:.1%}, "
          f"mean reward_frac {sum(r['reward_frac'] for r in rows) / n:.3f}, "
          f"mean reward_len {sum(r['reward_len'] for r in rows) / n:.3f}")


if __name__ == "__main__":
    main()

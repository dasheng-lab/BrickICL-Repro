"""A completion test set from an sft dev pool, for choosing checkpoints without touching val. (CPU only)

Same row format as step5_eval/make_test.py (prefix, target, pair, k, n_prefix, jump, ...) and the same cut, but
from the dev pool of step 3, whose models are disjoint from the training pool and from val. Rows are picked with
common.sampling.prompts: at most --per-model per model, |M| <= --max-k, a fixed seed.

Usage (from ~/RL):
  python step2_dev_test/make_dev_test.py $NZD_RUNS/sft_dev_v2 --out runs/dev_test/test.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import sampling  # noqa: E402
from common.files import write_jsonl, write_run_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pool", help="a step 3 dev pool (sft_dev_v2 or sft_dev_v3)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=600)
    ap.add_argument("--per-model", type=int, default=2)
    ap.add_argument("--max-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    stats = json.load(open(Path(args.pool) / "stats.json"))
    split = stats.get("args", {}).get("split")
    assert split != "val", "the dev test must not come from val"
    rows = sampling.prompts(args.pool, rows=args.rows, per_model=args.per_model, max_k=args.max_k, seed=args.seed)
    write_jsonl(args.out, rows)
    write_run_config(Path(args.out).parent, args, sampling.EXTERNAL)
    ks = np.array([r["k"] for r in rows])
    print(f"{len(rows)} rows from {len({r['source'] for r in rows})} models ({split}) -> {args.out}")
    print(f"  |M|: mean {ks.mean():.1f}, median {np.median(ks):.0f}, max {ks.max()}; "
          f"jump: {np.mean([r['jump'] for r in rows]):.1%}")
    print("  |M| histogram:", dict(sorted(Counter(ks.tolist()).items())))


if __name__ == "__main__":
    main()

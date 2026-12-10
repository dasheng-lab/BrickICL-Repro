"""Check an RFT / control training file before training. (CPU only)

  - every row has round "rft" (the official trainer silently drops rows whose round differs from the first row's)
  - every path ends with a newline and parses to its last part
  - no source of the dev pool or of val appears (sources are per split, so only sft rows are checked against dev)
  - the counts by origin match stats.json

Usage (from ~/RL): python step5_data/verify_data.py runs/r1/data/rft_exact --dev-pool $NZD_RUNS/sft_dev_v2
"""

import argparse
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.files import read_jsonl  # noqa: E402


def parse_error(path):
    from bricknet import parse_sample

    return parse_sample(path).error


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="directory with masked.jsonl and stats.json")
    ap.add_argument("--dev-pool", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = read_jsonl(Path(args.data) / "masked.jsonl")
    problems = Counter()
    problems["round not rft"] = sum(r["round"] != "rft" for r in rows)
    problems["no final newline"] = sum(not r["path"].endswith("\n") for r in rows)
    problems["split not sft"] = sum(r["split"] != "sft" for r in rows)
    dev = {json.loads(line)["source"] for line in open(Path(args.dev_pool) / "masked.jsonl")}
    problems["source in dev pool"] = sum(r["source"] in dev for r in rows if r["source"] is not None)
    with Pool(args.workers) as p:
        errs = p.map(parse_error, [r["path"] for r in rows], chunksize=64)
    problems["does not parse"] = sum(e is not None for e in errs)
    stats = json.loads((Path(args.data) / "stats.json").read_text())
    by = dict(Counter(r["origin"] for r in rows))
    problems["counts differ from stats.json"] = int(by != stats["by origin"])
    print(f"{len(rows)} rows, by origin {by}")
    for k, v in problems.items():
        print(f"  {'ok ' if v == 0 else 'BAD'} {k}: {v}")
    if any(problems.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()

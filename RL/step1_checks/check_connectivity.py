"""Is "connectivity" ever 0? Count connected components of every parsed sample. (CPU only)

In the BrickNet format every part after the first names the part it attaches to, so the parsed head of any text
should be one tree. If no sample has more than one component, connectivity carries no information as a reward.

Usage (from ~/RL): python step1_checks/check_connectivity.py --out runs/checks/connectivity.json
"""

import argparse
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

NZD = Path(os.environ.get("NZD_RUNS", "/home/nzd0420/brickICL/runs/nzd-supertry"))
sys.path.insert(0, os.environ.get("SRC", "/home/nzd0420/brickICL"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.files import read_jsonl  # noqa: E402


def components(text):
    from bricknet import parse_sample, tree_to_graph

    res = parse_sample(text if text.endswith("\n") else text + "\n")
    if not res.tree.parts:
        return 0, res.error is not None
    return len(tree_to_graph(res.tree).components), res.error is not None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--models", nargs="+", default=["frozen", "plain", "masked"])
    ap.add_argument("--completion-rows", type=int, default=400)
    args = ap.parse_args()
    texts = {}
    tests = {t["pair"]: t for t in read_jsonl(NZD / "eval_shared" / "val" / "test.jsonl")}
    for m in args.models:
        gen = NZD / "generation" / f"{m}.free.jsonl"
        if gen.exists():
            texts[f"{m} from scratch"] = [r["text"] for r in read_jsonl(gen)]
        comp = NZD / "report_metrics" / "forced" / "val" / f"{m}.jsonl"
        if comp.exists():
            rows = read_jsonl(comp)[: args.completion_rows]
            texts[f"{m} completion"] = [tests[r["pair"]]["prefix"] + s["text"] for r in rows for s in r["samples"]]
    out = {}
    with Pool(args.workers) as p:
        for name, ts in texts.items():
            res = p.map(components, ts, chunksize=16)
            c = Counter(n for n, _ in res)
            out[name] = {"samples": len(ts), "components": {str(k): v for k, v in sorted(c.items())},
                         "parse errors": sum(e for _, e in res)}
            print(name, out[name], flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

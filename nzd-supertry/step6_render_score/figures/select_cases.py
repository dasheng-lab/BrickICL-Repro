"""List the test rows that could make a good figure, as a markdown table.

A candidate is a row where the augmented model (the last of --models) wrote all of M correctly in at least
one of its samples and no other model did. The table is sorted so the visually clearer rows come first:
more missing parts, then off-path attachment. Picking from this list is done by eye; the choice goes into
cases.json next to this file.

Usage (repo root, bricknet env):
  python nzd-supertry/step6_render_score/figures/select_cases.py runs/nzd-supertry/eval_v2
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.assemble import MODELS, best_sample, case_id, load_captions, load_eval  # noqa: E402


def candidates(test, runs, models=MODELS, min_k=1):
    target, others = models[-1], models[:-1]
    out = []
    for pair, row in test.items():
        solved = {m: any(s["exact"] for s in runs[m][pair]["samples"]) for m in models}
        if not solved[target] or any(solved[m] for m in others) or row["k"] < min_k:
            continue
        best = {m: runs[m][pair]["samples"][best_sample(runs[m][pair]["samples"])]["placed"] for m in models}
        n_exact = sum(s["exact"] for s in runs[target][pair]["samples"])
        out.append({"id": case_id(pair), "pair": pair, "row": row, "best_placed": best, "n_exact": n_exact})
    out.sort(key=lambda c: (-c["row"]["k"], not c["row"]["jump"], c["row"]["source"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir", type=Path)
    ap.add_argument("--min-k", type=int, default=1, help="smallest M to list")
    args = ap.parse_args()

    test, runs = load_eval(args.eval_dir)
    captions = load_captions()
    cands = candidates(test, runs, min_k=args.min_k)
    target = MODELS[-1]
    print(f"{len(cands)} rows where only `{target}` wrote M exactly\n")
    print("| case | parts | missing | jump | best placed: " + " / ".join(MODELS) + f" | exact samples of {target} | caption |")
    print("|---|---:|---:|---|---|---:|---|")
    for c in cands:
        r = c["row"]
        placed = " / ".join(str(c["best_placed"][m]) for m in MODELS)
        print(f"| {c['id']} | {r['nodes']} | {r['k']} | {'yes' if r['jump'] else 'no'} | {placed} | {c['n_exact']} / 8 "
              f"| {captions[r['source']][:110]} |")


if __name__ == "__main__":
    main()

"""Build the RFT training file (or the same-size control) from step 4 samples. (CPU only)

Completion rows: for every prompt, the distinct sampled completions that pass the filter, best reward first, at
most --per-prompt of them; each becomes prefix (ground truth G \\ M) + sampled M, i.e. a full sequence in the
format of the training pool. Filters:
  exact      the completion is exactly M (every part, pose and colour; may be in another order than the reference)
  threshold  reward (Pose F1, colour ignored, parse failures 0) >= --threshold
Either way a completion must parse to its last part (so even --threshold 0 never keeps a broken sequence).
From-scratch rows (optional): samples that stopped on their own within 100 parts, parse, and are collision-free;
--gen-frac of the number of completion rows.
Original rows: --mix times the number of RFT rows, drawn from the training pool (what the starting model was
trained on), so the model keeps seeing its original distribution.

--control writes the control arm instead: original pool rows only, as many as the RFT file of the same arguments.

Training goes through the official trainer, which keeps only rows sharing the first row's "round" value, so every
row gets round = "rft". Paths end with a newline, like the pool's; EOS is appended by the trainer.

Usage (from ~/RL):
  python step5_data/build_rft.py --samples runs/r1/samples --pool $NZD_RUNS/sft_train_v2 --filter exact --out runs/r1/data/rft_exact
  python step5_data/build_rft.py ... --control --out runs/r1/data/control
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.files import read_jsonl, write_jsonl, write_run_config  # noqa: E402

ROUND = "rft"


def nl(text):
    return text if text.endswith("\n") else text + "\n"


def completion_rows(sample_dirs, filt, threshold, per_prompt):
    rows, seen_prompts, stats = [], 0, Counter()
    for d in sample_dirs:
        for f in sorted((Path(d) / "completion").glob("shard_*.jsonl")):
            for r in read_jsonl(f):
                seen_prompts += 1
                ok = [s for s in r["samples"]
                      if s["parses"] and (s["exact"] if filt == "exact" else s["reward"] >= threshold)]
                ok.sort(key=lambda s: -s["reward"])
                kept, texts = 0, set()
                for s in ok:
                    t = nl(s["text"])
                    if t in texts:
                        stats["duplicate texts dropped"] += 1
                        continue
                    texts.add(t)
                    rows.append({"source": r["source"], "sample_index": r.get("sample_index"), "pair": r["pair"],
                                 "split": "sft", "round": ROUND, "origin": "rft", "path": r["prefix"] + t,
                                 "k": r["k"], "jump": r["jump"], "reward": s["reward"],
                                 "verbatim": t.rstrip("\n") == r["target"].rstrip("\n")})
                    kept += 1
                    if kept == per_prompt:
                        break
                stats["prompts with a kept sample"] += kept > 0
    stats["prompts"] = seen_prompts
    return rows, stats


def generation_rows(files, n, rng):
    pool = [r for f in files for r in read_jsonl(f)
            if r["within_cap"] and r["parses"] and r["collision_free_len"] == r["n_actions"]]
    texts = list(dict.fromkeys(nl(r["text"]) for r in pool))  # distinct, in file order
    pick = rng.permutation(len(texts))[:n].tolist()
    return [{"source": None, "split": "sft", "round": ROUND, "origin": "gen", "path": texts[i]} for i in sorted(pick)], len(texts)


def original_rows(pool_dir, n, rng):
    with open(Path(pool_dir) / "masked.jsonl") as f:
        lines = f.readlines()
    pick = sorted(rng.choice(len(lines), size=min(n, len(lines)), replace=False).tolist())
    out = []
    for i in pick:
        r = json.loads(lines[i])
        out.append({"source": r["source"], "sample_index": r.get("sample_index"), "split": r.get("split", "sft"),
                    "round": ROUND, "origin": "orig", "path": nl(r["path"]), "k": r.get("k"), "jump": r.get("jump")})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", nargs="+", required=True, help="step 4 output directories (completion/, generation/)")
    ap.add_argument("--pool", required=True, help="the training pool of the starting model (its masked.jsonl)")
    ap.add_argument("--out", required=True, help="output directory; the training file is <out>/masked.jsonl")
    ap.add_argument("--filter", choices=["exact", "threshold"], default="exact")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--per-prompt", type=int, default=4)
    ap.add_argument("--gen-frac", type=float, default=0.25, help="from-scratch rows per completion row (0: none)")
    ap.add_argument("--mix", type=float, default=1.0, help="original rows per RFT row")
    ap.add_argument("--control", action="store_true", help="original rows only, as many as the RFT file")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    comp, stats = completion_rows(args.samples, args.filter, args.threshold, args.per_prompt)
    gen_files = [Path(d) / "generation" / "scored.jsonl" for d in args.samples]
    gen, gen_avail = generation_rows([f for f in gen_files if f.exists()], round(args.gen_frac * len(comp)), rng)
    rft = comp + gen
    n_orig = round(args.mix * len(rft))
    if args.control:
        rows = original_rows(args.pool, len(rft) + n_orig, np.random.default_rng(args.seed + 1))
    else:
        rows = rft + original_rows(args.pool, n_orig, rng)
    rows = [rows[i] for i in rng.permutation(len(rows))]
    out = Path(args.out)
    write_jsonl(out / "masked.jsonl", rows)

    by = Counter(r["origin"] for r in rows)
    summary = {
        "rows": len(rows), "by origin": dict(by), "completion filter": args.filter,
        "prompts": stats["prompts"], "prompts with a kept sample": stats["prompts with a kept sample"],
        "duplicate texts dropped": stats["duplicate texts dropped"],
        "from-scratch rows available": gen_avail,
        "jump share, rft completions": float(np.mean([r["jump"] for r in comp])) if comp else None,
        "verbatim share, rft completions": float(np.mean([r["verbatim"] for r in comp])) if comp else None,
        "|M| mean, rft completions": float(np.mean([r["k"] for r in comp])) if comp else None,
        "distinct sources, rft completions": len({r["source"] for r in comp}),
    }
    (out / "stats.json").write_text(json.dumps(summary, indent=1))
    write_run_config(out, args)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

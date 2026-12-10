"""Do the rewards of common/rewards.py reproduce step 11, and how much signal would they give? (CPU only)

1. Completion: re-score the stored step 11 samples (forced length and free stop) with rewards.completion and
   require the same n_p, m (with and without colour) and parse error for every sample; recompute the report's
   mean Pose F1 (mean over the samples of a row, then over rows).
2. From scratch: re-score step 9 free samples with rewards.generation and compare with the stored official
   `bricknet score` fields.
3. Signal: share of rows whose samples differ in reward (GRPO gets no gradient from the others; RFT can only
   select within them), by jump, for exact and for Pose F1.

Usage (from ~/RL): python step1_checks/check_rewards.py --out runs/checks/rewards.json
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import rewards  # noqa: E402
from common.files import read_jsonl, write_run_config  # noqa: E402

NZD = Path(os.environ.get("NZD_RUNS", "/home/nzd0420/brickICL/runs/nzd-supertry"))


def _rescore(job):
    t, r = job
    ref = rewards.realize(t["prefix"] + t["target"])
    out = []
    for s in r["samples"]:
        new = rewards.completion(t["prefix"], t["target"], s["text"], t["n_prefix"], t["k"], ref)
        same = all(new[key] == s[key] for key in ("n_generated", "m_pose", "m_pose_color", "parse_error"))
        out.append((same, new["f1"], new["reward"], new["exact"]))
    return out


def completion_check(test_file, sample_file, workers):
    tests = {t["pair"]: t for t in read_jsonl(test_file)}
    rows = read_jsonl(sample_file)
    with Pool(workers) as p:
        res = p.map(_rescore, [(tests[r["pair"]], r) for r in rows], chunksize=8)
    same = sum(x[0] for row in res for x in row)
    n = sum(len(row) for row in res)
    f1_row = [np.mean([x[1] for x in row]) for row in res]
    signal = {}
    for g, sel in {"all": lambda r: True, "jump": lambda r: r.get("jump"), "no jump": lambda r: not r.get("jump")}.items():
        idx = [i for i, r in enumerate(rows) if sel(r)]
        rew = [np.array([x[2] for x in res[i]]) for i in idx]
        ex = [np.array([x[3] for x in res[i]]) for i in idx]
        signal[g] = {
            "rows": len(idx),
            "reward varies": float(np.mean([v.std() > 0 for v in rew])),
            "exact varies": float(np.mean([v.std() > 0 for v in ex])),
            "any exact": float(np.mean([v.any() for v in ex])),
            "max reward >= 0.8": float(np.mean([v.max() >= 0.8 for v in rew])),
            "mean reward": float(np.mean([v.mean() for v in rew])),
        }
    return {"file": str(sample_file), "samples": n, "identical": same, "mean_pose_f1": float(np.mean(f1_row)),
            "signal": signal}


def _gen(row):
    g = rewards.generation(row["text"])
    t = rewards.cap(row["text"])
    return g, t


def generation_check(raw_file, scored_file, workers, limit):
    """scored_file was scored by `bricknet score` on the uncapped text, so compare on samples within 100 parts."""
    raw = read_jsonl(raw_file)[:limit]
    scored = read_jsonl(scored_file)[:limit]
    with Pool(workers) as p:
        res = p.map(_gen, raw, chunksize=4)
    n = agree = 0
    for (g, _), s in zip(res, scored):
        if s["n_actions"] > rewards.MAX_PARTS:
            continue
        n += 1
        valid = s["n_actions"] if s["invalid"] is None else s["invalid"]
        clean = None if s["collisions"] is None else min([valid] + s["collisions"])
        agree += g["valid_len"] == valid and g["collision_free_len"] == clean
    return {"file": str(raw_file), "compared": n, "agree": agree,
            "mean reward_frac": float(np.mean([g["reward_frac"] for g, _ in res])),
            "mean reward_len": float(np.mean([g["reward_len"] for g, _ in res]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--models", nargs="+", default=["masked", "frozen"])
    ap.add_argument("--gen-limit", type=int, default=64)
    args = ap.parse_args()
    out = {"completion": {}, "generation": {}}
    test = NZD / "eval_shared" / "val" / "test.jsonl"
    for m in args.models:
        for tag, f in (("forced", NZD / "report_metrics" / "forced" / "val" / f"{m}.jsonl"),
                       ("free", NZD / "report_metrics" / "completion" / "val" / f"{m}.jsonl")):
            if f.exists():
                out["completion"][f"{m} {tag}"] = r = completion_check(test, f, args.workers)
                print(f"[completion] {m} {tag}: {r['identical']}/{r['samples']} identical, Pose F1 {r['mean_pose_f1']:.3f}",
                      flush=True)
        raw = NZD / "generation" / f"{m}.free.jsonl"
        if raw.exists():
            out["generation"][m] = g = generation_check(raw, NZD / "generation" / f"{m}.free.scored.jsonl",
                                                        args.workers, args.gen_limit)
            print(f"[generation] {m}: {g['agree']}/{g['compared']} agree", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    write_run_config(Path(args.out).parent, args, rewards.EXTERNAL, name="run_config.rewards.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

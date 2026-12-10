"""Sample n completions per training prompt with the model's own stop and score them. One shard per call.

Prompts: common.sampling.prompts(pool, rows, per_model, max_k, select_seed), the same list for every shard;
shard i of S takes list[i::S]. Sampling: step 11's sample_free (temperature 1.0, top-k 20, top-p 0.95, EOS allowed
from the first token, cap 64 (|M| + 4) + 32 tokens). Scoring: common.rewards.completion on the CPU, in parallel.

Output: <out>/shard_<i>.jsonl, one row per prompt (the prompt fields, prefix and target included) with
  samples: [{text, eos, n_generated, m_pose, m_pose_color, parse_error, f1, f1_color, parses, exact, reward}]
and <out>/shard_<i>.done (timings). A shard with a .done file is skipped, so a run can be restarted.

Usage (from ~/RL, GPU machine):
  python step4_sample/sample_shard.py --pool $NZD_RUNS/sft_train_v2 --rows 2000 --n 16 --shards 1 --shard 0 \\
      --lora kulits/BrickNet-0.6B-PT --lora $NZD_RUNS/train_v2/masked/checkpoint-2000 --out runs/pilot/completion
"""

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import rewards, sampling  # noqa: E402
from common.files import write_jsonl, write_run_config  # noqa: E402


def score_row(job):
    r, comps = job
    ref = rewards.realize(r["prefix"] + r["target"])
    return [{"text": text, "eos": eos} | rewards.completion(r["prefix"], r["target"], text, r["n_prefix"], r["k"], ref)
            for text, eos in comps]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", required=True, help="step 3 training pool (its masked.jsonl)")
    ap.add_argument("--rows", type=int, default=None, help="prompts in total, over all shards (default: all)")
    ap.add_argument("--per-model", type=int, default=None)
    ap.add_argument("--max-k", type=int, default=20)
    ap.add_argument("--select-seed", type=int, default=0)
    ap.add_argument("--skip-pairs", default=None, help="jsonl whose 'pair' values are left out (e.g. the pilot)")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--lora", action="append", required=True, help="adapters merged in order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--token-budget", type=int, default=250_000, help="max sequences x tokens per generate call")
    ap.add_argument("--extra-parts", type=int, default=4, help="the token cap allows |M| + this many parts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=8, help="CPU processes for scoring")
    ap.add_argument("--limit", type=int, default=None, help="first N prompts of this shard (smoke tests)")
    args = ap.parse_args()

    out = Path(args.out)
    shard_file, done_file = out / f"shard_{args.shard:03d}.jsonl", out / f"shard_{args.shard:03d}.done"
    if done_file.exists():
        print(f"shard {args.shard}: already done ({done_file})")
        return
    skip = []
    if args.skip_pairs:
        skip = [json.loads(line)["pair"] for line in open(args.skip_pairs)]
    rows = sampling.prompts(args.pool, rows=args.rows, per_model=args.per_model, max_k=args.max_k,
                            seed=args.select_seed, skip_pairs=skip)
    rows = rows[args.shard :: args.shards][: args.limit]
    write_run_config(out, args, rewards.EXTERNAL + sampling.EXTERNAL, name=f"run_config.shard_{args.shard:03d}.json")

    device, dtype = sampling.device_and_dtype(args.device)
    t0 = time.time()
    model, tok = sampling.load(args.model, args.lora, dtype, device)
    t1 = time.time()
    print(f"shard {args.shard}/{args.shards}: {len(rows)} prompts x {args.n} on {device}, {args.lora}", flush=True)
    # a different seed per shard; sample_free adds the chunk's first row index
    comps = sampling.sample_free(model, tok, rows, args.n, args.token_budget, args.seed + 1_000_003 * args.shard,
                                 device, args.extra_parts)
    t2 = time.time()
    del model
    with get_context("spawn").Pool(args.workers) as p:  # spawn: the parent holds a CUDA context
        scored = p.map(score_row, list(zip(rows, comps)), chunksize=4)
    t3 = time.time()
    write_jsonl(shard_file, [r | {"samples": s} for r, s in zip(rows, scored)])
    n = len(rows) * args.n
    timing = {"prompts": len(rows), "samples": n, "load_s": t1 - t0, "sample_s": t2 - t1, "score_s": t3 - t2,
              "samples_per_s": n / max(t2 - t1, 1e-9), "device": device}
    done_file.write_text(json.dumps(timing) + "\n")
    print(f"shard {args.shard}: wrote {shard_file}; {json.dumps(timing)}", flush=True)


if __name__ == "__main__":
    main()

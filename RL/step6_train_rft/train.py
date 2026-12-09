"""Train a fresh LoRA on an RFT (or control) file, with the official trainer and nzd-supertry's settings.

Derived from nzd-supertry/step4_train/train.py (read only; its sha256 goes into run_config.json). The same thin
launcher around baseline/bricknet/BrickNet/scripts/train.py in `pt` mode: path + EOS, loss on the whole sequence,
one pass over the file (rows / 32 steps), lr 1e-4, 5% warmup, micro-batch 8 with 4 accumulation passes, the
gradient-accumulation loss fix, no torch.compile. Differences:

  --data / --dev   one jsonl file each instead of a pool directory and an arm
  --pt-adapter     repeatable; every adapter is merged into the base before the new LoRA is added, so training can
                   start from the round-1 masked model (official PT, then masked checkpoint-2000). Upstream's
                   --pt_adapter is already repeatable; only the nzd launcher passed one.

Evaluation loads the result as --lora PT --lora <start checkpoint> --lora <this run's checkpoint>.

Usage (from ~/RL, GPU machine):
  python step6_train_rft/train.py --data runs/r1/data/rft_exact/masked.jsonl --dev $NZD_RUNS/sft_dev_v2/masked.jsonl \\
      --output runs/r1/train/rft_exact
"""

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

RFT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RFT))
from common.files import sha256, write_run_config  # noqa: E402

SRC = Path(os.environ.get("SRC", "/home/nzd0420/brickICL"))
UPSTREAM = SRC / "baseline/bricknet/BrickNet/scripts/train.py"
DERIVED_FROM = SRC / "nzd-supertry/step4_train/train.py"
NZD_RUNS = Path(os.environ.get("NZD_RUNS", SRC / "runs/nzd-supertry"))


def dev_curve(output):
    states = sorted(Path(output).glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    if not states:
        return []
    log = json.loads(states[-1].read_text())["log_history"]
    return [(e["step"], e["eval_loss"]) for e in log if "eval_loss" in e]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="training jsonl (step5_data/build_rft.py)")
    ap.add_argument("--dev", required=True, help="dev jsonl for the loss curve, models disjoint from --data")
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--pt-adapter", action="append", default=None,
                    help="adapters merged before training, in order (default: official PT, round-1 masked)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--dev-samples", type=int, default=0, help="dev rows per evaluation (0: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="override the step count (smoke tests)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()
    adapters = args.pt_adapter or ["kulits/BrickNet-0.6B-PT", str(NZD_RUNS / "train_v2/masked/checkpoint-2000")]

    output = Path(args.output)
    with open(args.data) as f:
        n_rows = sum(1 for _ in f)
    with open(args.data) as f:
        rounds = {json.loads(line)["round"] for line in f}
    assert len(rounds) == 1, f"rows with different rounds would be dropped by the trainer: {rounds}"

    spec = importlib.util.spec_from_file_location("bricknet_train", UPSTREAM)
    up = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(up)
    recipe = up.RECIPES["pt"]
    batch = recipe["global_batch_size"]
    if batch % args.micro_batch:
        ap.error(f"--micro-batch must divide {batch}")
    steps = args.max_steps or math.ceil(n_rows * args.epochs / batch)
    recipe.update(train_iters=steps, lr=args.lr, warmup_iters=max(1, round(args.warmup_frac * steps)),
                  eval_interval=args.eval_every, save_interval=args.eval_every, val_samples=args.dev_samples or 10**9)

    upstream_arguments = up.TrainingArguments

    def training_arguments(**kw):
        kw.update(save_total_limit=None, seed=args.seed, data_seed=args.seed, logging_steps=25,
                  torch_compile=args.compile, eval_on_start=True,
                  per_device_train_batch_size=args.micro_batch, per_device_eval_batch_size=args.micro_batch,
                  gradient_accumulation_steps=batch // args.micro_batch)
        return upstream_arguments(**kw)

    up.TrainingArguments = training_arguments
    up.LoraTrainer.loss_is_scaled_for_ga = False  # see nzd-supertry/step4_train/train.py

    write_run_config(output, args, [UPSTREAM, DERIVED_FROM], recipe=dict(recipe), adapters=adapters, steps=steps,
                     train_rows=n_rows, train_sha256=sha256(args.data), dev_sha256=sha256(args.dev))
    print(f"[rft] {args.data}: {n_rows} rows, {steps} steps of {batch}, lr {args.lr}, start {adapters}", flush=True)

    sys.argv = [str(UPSTREAM), "pt", "--model", args.model]
    for a in adapters:
        sys.argv += ["--pt_adapter", a]
    sys.argv += ["--paths", args.data, "--val_paths", args.dev, "--output", str(output),
                 "--scratch", str(output / "scratch")] + (["--resume"] if args.resume else [])
    t0 = time.time()
    up.main()
    hours = (time.time() - t0) / 3600

    import torch

    curve = dev_curve(output)
    best = min(curve, key=lambda x: x[1]) if curve else None
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    summary = {"hours": round(hours, 3), "peak_gpu_gb": peak and round(peak, 1), "dev_curve": curve,
               "best_step": best and best[0], "best_dev_loss": best and best[1], "start_adapters": adapters}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[rft] done in {hours:.2f} h; dev loss by step: {curve}", flush=True)


if __name__ == "__main__":
    main()

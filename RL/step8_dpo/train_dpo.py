"""DPO on the step 5 preference pairs: a fresh LoRA on top of the merged start, the start itself as reference.

  base        Qwen3-0.6B with --start adapters merged in order (e.g. official PT, round-1 masked, the RFT checkpoint)
  policy      base + a new LoRA with upstream's PT shape (r 32, alpha 32, no dropout, all attention and MLP
              projections; COMMON / RECIPES["pt"] in baseline/bricknet/BrickNet/scripts/train.py)
  reference   the same model with the LoRA disabled, i.e. the base: no second copy in memory
  loss        -log sigmoid(beta * ((log pi(c) - log ref(c)) - (log pi(r) - log ref(r))))
              + sft_weight * NLL(chosen) / tokens        (log p summed over completion tokens and EOS only)
Logits are computed on the completion span only (hidden states -> lm_head), as in eos_check/score_eos.py.
Checkpoints are adapter directories (checkpoint-<step>), loadable after the start adapters with --lora, so step 7
evaluates them like any other arm; summary.json has the same keys as step6_train_rft/train.py.

Usage (from ~/RL, GPU machine):
  python step8_dpo/train_dpo.py --pairs runs/r1/data/dpo/pairs.jsonl --output runs/r1/train/dpo \\
      --start kulits/BrickNet-0.6B-PT --start $NZD_RUNS/train_v2/masked/checkpoint-2000 --start runs/r1/train/rft_exact/checkpoint-N
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.files import read_jsonl, sha256, write_run_config  # noqa: E402

LORA = dict(r=32, lora_alpha=32.0, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


def load_policy(model_name, start, dtype, device, grad_ckpt):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    for a in start:
        model = PeftModel.from_pretrained(model, a).merge_and_unload()
    if grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(bias="none", task_type="CAUSAL_LM", **LORA))
    tok = AutoTokenizer.from_pretrained(model_name)
    return model, tok


def encode(tok, pairs):
    """[(prompt ids, chosen ids + EOS, rejected ids + EOS)], and how many re-tokenize differently when joined."""
    out, mismatched = [], 0
    for p in pairs:
        pi = tok.encode(p["prompt"], add_special_tokens=False)
        ids = []
        for key in ("chosen", "rejected"):
            c = tok.encode(p[key], add_special_tokens=False)
            mismatched += tok.encode(p["prompt"] + p[key], add_special_tokens=False) != pi + c
            ids.append(c + [tok.eos_token_id])
        out.append((pi, ids[0], ids[1]))
    return out, mismatched


def seq_logps(model, tok, items, device):
    """Summed log p of each completion given its prompt. items: [(prompt ids, completion ids)]."""
    seqs = [p + c for p, c in items]
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), tok.pad_token_id or tok.eos_token_id, device=device)
    attn = torch.zeros_like(ids)
    for j, s in enumerate(seqs):  # right padding keeps positions equal to the unpadded sequence
        ids[j, : len(s)] = torch.tensor(s, device=device)
        attn[j, : len(s)] = 1
    inner = model.get_base_model()
    hidden = inner.model(input_ids=ids, attention_mask=attn).last_hidden_state
    out, ntok = [], []
    for j, (p, c) in enumerate(items):
        lp, lc = len(p), len(c)
        logits = inner.lm_head(hidden[j, lp - 1 : lp - 1 + lc]).float().log_softmax(-1)
        out.append(logits.gather(-1, ids[j, lp : lp + lc, None])[:, 0].sum())
        ntok.append(lc)
    return torch.stack(out), torch.tensor(ntok, device=device, dtype=torch.float32)


def batch_loss(model, tok, batch, beta, sft_weight, device):
    items = [(p, c) for p, c, _ in batch] + [(p, r) for p, _, r in batch]
    with torch.no_grad(), model.disable_adapter():
        ref, _ = seq_logps(model, tok, items, device)
    pol, ntok = seq_logps(model, tok, items, device)
    n = len(batch)
    margin = (pol[:n] - ref[:n]) - (pol[n:] - ref[n:])
    loss = -F.logsigmoid(beta * margin).mean()
    if sft_weight:
        loss = loss + sft_weight * (-(pol[:n] / ntok[:n])).mean()
    return loss, margin.detach()


def evaluate(model, tok, data, micro, beta, device):
    model.eval()
    margins = []
    with torch.no_grad():
        for i in range(0, len(data), micro):
            _, m = batch_loss(model, tok, data[i : i + micro], beta, 0.0, device)
            margins.append(m)
    model.train()
    m = torch.cat(margins)
    return {"loss": float(-F.logsigmoid(beta * m).mean()), "accuracy": float((m > 0).float().mean()),
            "margin": float(m.mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--start", action="append", required=True, help="adapters merged into the base, in order")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft-weight", type=float, default=0.0, help="NLL on the chosen completion (0: plain DPO)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=32, help="pairs per optimizer step")
    ap.add_argument("--micro-batch", type=int, default=4, help="pairs per forward pass")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--dev-frac", type=float, default=0.02, help="pairs held out, by source model, for the curve")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.batch % args.micro_batch:
        ap.error("--micro-batch must divide --batch")
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    out = Path(args.output)

    pairs = read_jsonl(args.pairs)
    sources = sorted({p["source"] for p in pairs})
    rng = np.random.default_rng(args.seed)
    dev_src = set(rng.choice(sources, size=max(1, round(args.dev_frac * len(sources))), replace=False).tolist())
    model, tok = load_policy(args.model, args.start, dtype, device, args.grad_ckpt)
    data, mismatched = encode(tok, pairs)
    train = [d for d, p in zip(data, pairs) if p["source"] not in dev_src]
    dev = [d for d, p in zip(data, pairs) if p["source"] in dev_src]
    steps = args.max_steps or math.ceil(len(train) * args.epochs / args.batch)
    warm = max(1, round(args.warmup_frac * steps))
    write_run_config(out, args, external=[], pairs_sha256=sha256(args.pairs), train_pairs=len(train),
                     dev_pairs=len(dev), steps=steps, token_mismatches=mismatched, lora=LORA)
    print(f"[dpo] {len(train)} train / {len(dev)} dev pairs, {steps} steps of {args.batch}, beta {args.beta}, "
          f"lr {args.lr}, token mismatches {mismatched}, start {args.start}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.998), eps=1e-5, weight_decay=0.033)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.01, 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    curve = [(0, evaluate(model, tok, dev, args.micro_batch, args.beta, device))] if dev else []
    if curve:
        print(f"[dpo] step 0 dev {curve[-1][1]}", flush=True)
    model.train()
    order = []
    t0 = time.time()
    for step in range(1, steps + 1):
        if len(order) < args.batch:
            order += rng.permutation(len(train)).tolist()
        idx, order = order[: args.batch], order[args.batch :]
        opt.zero_grad(set_to_none=True)
        acc, margins = 0.0, []
        for i in range(0, args.batch, args.micro_batch):
            loss, m = batch_loss(model, tok, [train[j] for j in idx[i : i + args.micro_batch]], args.beta,
                                 args.sft_weight, device)
            (loss * args.micro_batch / args.batch).backward()
            acc += loss.item() * args.micro_batch / args.batch
            margins.append(m)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0 or step == 1:
            m = torch.cat(margins)
            print(f"[dpo] step {step}/{steps} loss {acc:.4f} acc {(m > 0).float().mean():.3f} "
                  f"margin {m.mean():.3f} lr {sched.get_last_lr()[0]:.2e} ({time.time() - t0:.0f} s)", flush=True)
        if step % args.eval_every == 0 or step == steps:
            if dev:
                curve.append((step, evaluate(model, tok, dev, args.micro_batch, args.beta, device)))
                print(f"[dpo] step {step} dev {curve[-1][1]}", flush=True)
            model.save_pretrained(out / f"checkpoint-{step}")
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
    best = max(curve, key=lambda x: x[1]["accuracy"]) if curve else None
    summary = {"hours": round((time.time() - t0) / 3600, 3), "peak_gpu_gb": peak and round(peak, 1),
               "dev_curve": curve, "best_step": best and best[0], "start_adapters": args.start}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[dpo] done: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()

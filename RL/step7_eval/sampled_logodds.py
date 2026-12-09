"""Sampled Δlog-odds as sunshq defines it (runs/structural_eval_20261115), for our models. (GPU, bricknet env)

sunshq's definition, used here unchanged: 18 val sources, each in the reference-as-in-data ("original") and the
stretched-reference ("stretched") condition, 4 samples per condition (temperature 1, top-k 20, top-p 0.95, no
caption), with and without the first part given (p0 / p1). A sample shows the long feature when the subtree it
builds holds at least as many of the extra part as the long target; k = samples with it, out of 4;
  Δ = mean over sources of  ln((k_s + 0.5) / (4 − k_s + 0.5))  −  ln((k_o + 0.5) / (4 − k_o + 0.5)),
95% interval from 2000 resamples of the sources (seed 0). Pose F1 is on the first target-length parsed parts.

Read only from sunshq's folder: p{0,1}_inputs.jsonl, protocol.json (batch plan, seeds, token caps), and
score_results.py, whose score_row / summarize_completion do the scoring. The generation loop copies
run_inference.py: same batches, same seeds, same sampling, so `--arm masked` must reproduce sunshq's
p{0,1}.masked.jsonl and its Δ (+0.197 / +2.611); run it first as the check.

Usage (from ~/RL, after `source env.sh`):
  python step7_eval/sampled_logodds.py --arm masked --model runs/start_merged/masked
  python step7_eval/sampled_logodds.py --arm grpo --model runs/start_merged/masked --lora runs/r1/train/grpo/checkpoint-300
  python step7_eval/sampled_logodds.py --report masked grpo          # table, and a check against sunshq's masked
"""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SUNSHQ = Path(os.environ.get("SUNSHQ", "/home/sunshq114514/brickICL"))
PROTO = SUNSHQ / "runs/structural_eval_20261115"
OUT = Path("runs/r1/eval/val/sampled_logodds")


def read(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]


def load_scorer():
    # sunshq's brickicl first: score_results imports brickicl.eval.match (same file as nzd's, but be exact)
    sys.path.insert(0, str(SUNSHQ))
    spec = importlib.util.spec_from_file_location("sunshq_score_results", PROTO / "score_results.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # so the process pool can pickle score_row by its module name
    spec.loader.exec_module(mod)
    return mod


def generate(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": "cuda"},
                                                 attn_implementation="sdpa", local_files_only=True)
    for lora in args.lora:
        model = PeftModel.from_pretrained(model, lora, local_files_only=True).merge_and_unload()
    model.eval()
    model.config.use_cache = True
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True, padding_side="left")
    tok.pad_token = tok.eos_token
    model.generation_config.pad_token_id = tok.eos_token_id

    plan = json.loads((PROTO / "protocol.json").read_text())["batch_plan"]
    OUT.mkdir(parents=True, exist_ok=True)
    for prime in (0, 1):
        inputs = {r["id"]: r for r in read(PROTO / f"p{prime}_inputs.jsonl")}
        dest = OUT / f"p{prime}.{args.arm}.jsonl"
        if dest.exists() and len(read(dest)) == 36:
            continue
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w", buffering=1) as f:
            for gi, group in enumerate(plan):
                rows = [inputs[k] for k in group["ids"]]
                batch = tok([r["prefix"] for r in rows for _ in range(4)], add_special_tokens=False, padding=True,
                            return_tensors="pt").to("cuda")
                torch.manual_seed(group["seed"])
                start = time.time()
                with torch.inference_mode():
                    out = model.generate(**batch, max_new_tokens=group["max_new_tokens"], do_sample=True,
                                         temperature=1., top_k=20, top_p=.95,
                                         eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
                gen = out[:, batch.input_ids.shape[1]:].cpu().tolist()
                for j, row in enumerate(rows):
                    samples = []
                    for ids in gen[j * 4:(j + 1) * 4]:
                        eos = tok.eos_token_id in ids
                        ids = ids[:ids.index(tok.eos_token_id)] if eos else ids
                        samples.append({"text": tok.decode(ids, skip_special_tokens=True), "eos_emitted": eos,
                                        "hit_token_cap": not eos, "tokens": len(ids)})
                    rec = {k: row[k] for k in ("id", "source_key", "condition", "n_prefix", "k_short", "k_long",
                                               "expected", "prime")}
                    rec.update(arm=args.arm, model=args.model, lora=args.lora, samples=samples, plan_group=gi,
                               seed=group["seed"], max_new_tokens=group["max_new_tokens"],
                               prefix_sha256=hashlib.sha256(row["prefix"].encode()).hexdigest())
                    f.write(json.dumps(rec) + "\n")
                print(args.arm, f"p{prime}", gi + 1, "/", len(plan), round(time.time() - start, 1), "s", flush=True)
                del out, batch
                gc.collect()
                torch.cuda.empty_cache()
        tmp.replace(dest)


def score(arm, scorer):
    res = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for prime in (0, 1):
            inputs = {r["id"]: r for r in read(PROTO / f"p{prime}_inputs.jsonl")}
            recs = read(OUT / f"p{prime}.{arm}.jsonl")
            assert len(recs) == 36 and {r["id"] for r in recs} == set(inputs)
            scored = list(pool.map(scorer.score_row, [(inputs[r["id"]], r) for r in recs], chunksize=1))
            (OUT / f"p{prime}.{arm}.scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scored))
            res[str(prime)] = scorer.summarize_completion(scored)
    (OUT / f"metrics.{arm}.json").write_text(json.dumps(res, indent=2))
    return res


def report(arms, scorer):
    m = {a: score(a, scorer) for a in arms}
    lines = ["# Sampled Δlog-odds (sunshq's definition, runs/structural_eval_20261115)", ""]
    if "masked" in m:
        ref = json.loads((PROTO / "metrics.masked.json").read_text())["completion"]
        same = {p: sum(a["samples"] == b["samples"] for a, b in
                       zip(read(OUT / f"p{p}.masked.jsonl"), read(PROTO / f"p{p}.masked.jsonl"))) for p in (0, 1)}
        lines += [f"Check, masked vs sunshq's file: identical sample rows p0 {same[0]}/36, p1 {same[1]}/36; "
                  f"Δ p0 {m['masked']['0']['delta']:+.3f} (sunshq {ref['0']['delta']:+.3f}), "
                  f"p1 {m['masked']['1']['delta']:+.3f} (sunshq {ref['1']['delta']:+.3f})", ""]
    for prime, title in (("0", "No first part given"), ("1", "First part given")):
        lines += [f"## {title}", "", "| Model | Sampled Δlog-odds [95% CI] | Pose F1 original | Pose F1 stretched | Parse rate |",
                  "|---|---:|---:|---:|---:|"]
        for a in arms:
            c = m[a][prime]
            lo, hi = c["delta_ci95"]
            lines.append(f"| {a} | {c['delta']:+.3f} [{lo:+.2f}, {hi:+.2f}] | {c['f1']['original']:.4f} | "
                         f"{c['f1']['stretched']:.4f} | {c['parse']:.3f} |")
        lines.append("")
    text = "\n".join(lines)
    (OUT / "report.md").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm")
    ap.add_argument("--model", default="runs/start_merged/masked")
    ap.add_argument("--lora", nargs="*", default=[])
    ap.add_argument("--report", nargs="+")
    args = ap.parse_args()
    if args.report:
        report(args.report, load_scorer())
    else:
        generate(args)


if __name__ == "__main__":
    main()

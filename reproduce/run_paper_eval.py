"""Run the saved paper protocol on one recovered or newly trained checkpoint."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer


HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("BRICKICL_PROJECT", "/root/brickICL"))
ARCHIVE = Path(os.environ.get("BRICKICL_RECOVERY", "/root/brickicl-recovery-20261201"))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def build_plan(source, scorer, base, arm, adapters, layout, samples):
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    pairs = defaultdict(set)
    ids = set()
    for r in rows:
        pairs[r["source_key"]].add(r["condition"])
        ids.add(r["id"])
        if r["prime"] != 1 or hashlib.sha256(r["prefix"].encode()).hexdigest() != r["prefix_sha256"]:
            raise ValueError(f"The paper input prefix changed in {r['id']}")
    if len(rows) != 200 or len(ids) != 200 or len(pairs) != 100:
        raise ValueError("Expected 200 distinct inputs for 100 paired works")
    if any(s != {"original", "stretched"} for s in pairs.values()):
        raise ValueError("The original and stretched conditions must be paired")
    is_frontier = all(r.get("layout") == "masked_frontier_walk" for r in rows)
    if is_frontier != (layout == "frontier"):
        raise ValueError("The evaluation inputs belong to the other traversal protocol")
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
    prefix_lengths = {r["id"]: len(tokenizer.encode(r["prefix"], add_special_tokens=False)) for r in rows}
    rows.sort(key=lambda r: (prefix_lengths[r["id"]], r["id"]))
    batches = []
    for offset in range(0, len(rows), 8):
        batch = rows[offset:offset + 8]
        limit = max(512, 64 * max(r["k_long"] for r in batch) + 256)
        if max(prefix_lengths[r["id"]] for r in batch) + limit > 6400:
            raise ValueError("A prepared batch exceeds the paper's context budget")
        batches.append({"ids": [r["id"] for r in batch], "seed": 20261122 + offset * 1009,
                        "max_new_tokens": limit})
    model = {"arm": arm, "base": str(base), "adapters": [str(p) for p in adapters],
             "local_weight_sha256": {
                 str(p): digest(p / "adapter_model.safetensors") for p in adapters
             }}
    return {"models": [model], "input_sha256": digest(source), "scoring_sha256": digest(scorer),
            "layout": layout, "batch_plan": batches, "no_eos_samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--adapter", action="append", type=Path, default=[])
    parser.add_argument("--layout", choices=("dfs", "frontier"), default="dfs")
    parser.add_argument("--no-eos-samples", type=int, choices=(64, 256), default=64)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output-root", type=Path, default=PROJECT / "runs/restored_paper_eval")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", args.arm):
        parser.error("provide an experiment name")
    source = args.inputs or (
        ARCHIVE / "historical/previous/evaluation/p1_inputs.jsonl" if args.layout == "dfs"
        else PROJECT / "runs/restored_paper_eval/inputs/frontier/p1_inputs.jsonl"
    )
    script_root = PROJECT / "reproduce"
    scripts = script_root / "paper_protocol" / args.layout
    base = PROJECT / "models/Qwen3-0.6B"
    adapters = [p.resolve(strict=True) for p in args.adapter]
    output = args.output_root / f"{args.arm}_{args.layout}_{args.no_eos_samples}"
    output.mkdir(parents=True, exist_ok=True)
    for name in ("reference_scoring.py", "run_eval.py"):
        old = scripts / name
        new = output / name
        if new.exists() and digest(new) != digest(old):
            raise ValueError(f"Preserved evaluation script changed in {output}")
        if not new.exists():
            shutil.copyfile(old, new)
    testfile = output / "p1_inputs.jsonl"
    if testfile.exists() and digest(testfile) != digest(source):
        raise ValueError("The run directory already contains different evaluation inputs")
    if not testfile.exists():
        shutil.copyfile(source, testfile)
    plan = build_plan(testfile, output / "reference_scoring.py", base, args.arm,
                      adapters, args.layout, args.no_eos_samples)
    plan_path = output / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError("Use a different experiment name to evaluate different weights or inputs")
    else:
        plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(PROJECT), env.get("PYTHONPATH"))))
    subprocess.run([sys.executable, "-u", str(output / "run_eval.py")], env=env, check=True)
    scored = output / "results" / args.arm / "teacher_forced_dlo.csv"
    if not scored.exists():
        command = [sys.executable, str(script_root / "evaluate_dlo.py"), "--inputs", str(testfile),
                   "--base", str(base), "--out", str(scored)]
        for p in adapters:
            command.extend(("--adapter", str(p)))
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()

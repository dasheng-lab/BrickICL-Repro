"""Re-run the paper's teacher-forced DLO protocol on the archived DFS inputs."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


OFFICIAL_ADAPTER_SHA256 = "9073be9ee47c77085387561113e912e29ac53a71d49fcb20205e598f47d2f553"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", action="append", default=[], type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.inputs.read_text(encoding="utf-8").splitlines() if line.strip()]
    case_keys = [(r["source_key"], r["condition"]) for r in rows]
    if len(case_keys) != 200 or len(set(case_keys)) != 200:
        raise ValueError("the paper protocol requires 100 unique original/stretch pairs")
    conditions = defaultdict(set)
    for key, condition in case_keys:
        conditions[key].add(condition)
    if len(conditions) != 100 or any(v != {"original", "stretched"} for v in conditions.values()):
        raise ValueError("unpaired DFS cases")
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    examples = []
    for record in rows:
        prefix = tokenizer.encode(record["prefix"], add_special_tokens=False)
        tokens = tokenizer.encode(record["target_long"], add_special_tokens=False)
        if not prefix or not tokens or tokenizer.eos_token_id in tokens:
            raise ValueError(f"invalid prefix/target token boundary in {record['id']}")
        if tokenizer.decode(prefix + tokens, clean_up_tokenization_spaces=False) != record["prefix"] + record["target_long"]:
            raise ValueError(f"the tokenizer did not preserve the target in {record['id']}")
        examples.append((prefix, tokens + [tokenizer.eos_token_id]))
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map={"": "cuda"},
        attn_implementation="sdpa", local_files_only=True,
    )
    for adapter in args.adapter:
        if adapter.name == "BrickNet-0.6B-PT":
            with (adapter / "adapter_model.safetensors").open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != OFFICIAL_ADAPTER_SHA256:
                    raise ValueError("the official adapter does not match the one evaluated in the paper")
        model = PeftModel.from_pretrained(model, str(adapter.resolve()), local_files_only=True).merge_and_unload()
    model.eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(".partial")
    deltas = defaultdict(dict)
    with torch.inference_mode(), pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "condition", "target_tokens_including_eos", "logp", "eos_logp", "log_odds"))
        for index, ((key, condition), (prefix, target)) in enumerate(zip(case_keys, examples)):
            ids = torch.tensor([prefix + target], device="cuda")
            logits = model(ids[:, :-1], use_cache=False, logits_to_keep=len(target)).logits[0].float()
            lp = -torch.nn.functional.cross_entropy(logits, ids[0, len(prefix):], reduction="none")
            if index == 0:
                masked = ids.clone()
                masked[:, :len(prefix)] = -100
                reference = model(ids, labels=masked, use_cache=False).loss.item()
                if abs(reference + lp.mean().item()) >= 0.01:
                    raise ValueError("target loss did not agree with the masked-label calculation")
            logp = lp.double().sum().item()
            if not math.isfinite(logp) or logp >= 0:
                raise ValueError(f"invalid complete-target log probability for {key}")
            log_odds = logp - math.log(-math.expm1(logp))
            deltas[key][condition] = log_odds
            writer.writerow((key, condition, len(target), logp, lp[-1].item(), log_odds))
    pending.replace(args.out)
    shifts = [values["stretched"] - values["original"] for values in deltas.values()]
    print(json.dumps({"works": len(shifts), "mean_dlo": math.fsum(shifts) / len(shifts),
                      "positive_works": sum(x > 0 for x in shifts)}))


if __name__ == "__main__":
    main()

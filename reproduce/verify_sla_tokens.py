"""Streaming tokenizer validation for the restored paired-order data."""

import argparse
import json
from itertools import islice
from pathlib import Path

from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    proof = args.run / "verified.json"
    summary = json.loads(proof.read_text())
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    lengths = {}
    for split, expected in (("train", summary["train_pairs"]), ("dev", summary["dev_pairs"])):
        for arm in ("plain", "masked"):
            count, maximum = 0, 0
            with (args.run / f"sft_{split}_v2" / f"{arm}.jsonl").open(encoding="utf-8") as stream:
                while lines := list(islice(stream, 96)):
                    paths = [json.loads(line)["path"] for line in lines]
                    ids = tokenizer(paths, add_special_tokens=False, return_attention_mask=False)["input_ids"]
                    count += len(ids)
                    maximum = max(maximum, max(map(len, ids)))
            if count != expected or maximum > 6400:
                raise ValueError(f"{split}/{arm} has {count} paths and maximum length {maximum}")
            lengths[f"{split}/{arm}"] = {"paths": count, "maximum_tokens": maximum}
            print(split, arm, count, maximum, flush=True)
    summary["tokenizer_check"] = "passed"
    summary["token_lengths"] = lengths
    pending = proof.with_suffix(".partial")
    pending.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pending.replace(proof)


if __name__ == "__main__":
    main()

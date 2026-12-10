"""Merge ordered adapters into a vLLM-compatible starting checkpoint; --check verifies logits."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import sampling  # noqa: E402
from common.files import write_run_config  # noqa: E402


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def portable(base, out):
    """Make <out> loadable by transformers 4.x: the base model's tokenizer files, and torch_dtype in config.json."""
    import shutil

    from huggingface_hub import snapshot_download

    src = Path(base) if Path(base).is_dir() else Path(snapshot_download(base, allow_patterns=[*TOKENIZER_FILES, 'config.json']))
    for f in TOKENIZER_FILES:
        shutil.copyfile(src / f, out / f)
    (out / "chat_template.jinja").unlink(missing_ok=True)  # the base tokenizer_config.json has its own
    # the merge does not change the architecture, and 5.x moved rope_theta into rope_parameters, which 4.x reads
    # as the default 10000 instead of 1e6: use the base model's config.json
    shutil.copyfile(src / 'config.json', out / 'config.json')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--lora", action="append", required=True, help="adapters merged in order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--portable-only", action="store_true", help="only fix the files of an existing --out")
    ap.add_argument("--pool", default=None, help="pool for --check prompts (default $ORDER_RUNS/train)")
    args = ap.parse_args()

    out = Path(args.out)
    if args.portable_only:
        portable(args.model, out)
        print(f"made {out} readable by transformers 4.x")
        return
    model, tok = sampling.load(args.model, args.lora, torch.bfloat16, "cpu")
    model.save_pretrained(out, safe_serialization=True)
    portable(args.model, out)
    write_run_config(out, args, sampling.EXTERNAL, name="merge_config.json")
    print(f"saved {args.model} + {args.lora} -> {out}")

    if args.check:
        import os

        from transformers import AutoModelForCausalLM

        pool = args.pool or os.path.join(os.environ["ORDER_RUNS"], "train")
        rows = sampling.prompts(pool, rows=4, max_k=10, seed=123)
        saved = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16).eval()
        worst = 0.0
        with torch.inference_mode():
            for r in rows:
                ids = torch.tensor([tok.encode(r["prefix"] + r["target"], add_special_tokens=False)])
                a, b = model(ids).logits.float(), saved(ids).logits.float()
                worst = max(worst, (a - b).abs().max().item())
        result = {"prompts": len(rows), "max_abs_logit_diff": worst}
        (out / "merge_check.json").write_text(json.dumps(result) + "\n")
        print(json.dumps(result))
        assert worst == 0.0, "the saved checkpoint does not reproduce the merge"


if __name__ == "__main__":
    main()

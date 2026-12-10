"""Measure new valid/collision-free bricks, excluding the supplied starting brick."""
import argparse
import json
from pathlib import Path
from statistics import mean

from brickicl.jsonl import read_jsonl


def score(text):
    from bricknet import parse_sample, serialize_tree, score_text
    from bricknet.score import collision_free_prefix
    text = "\n".join(text.splitlines()[:199]) + "\n"
    parsed = parse_sample(text)
    n = len(parsed.tree.parts)
    valid = max(0, min(99, n - 1))
    collisions, clean = [], 0
    if n:
        _, _, collisions = score_text(serialize_tree(parsed.tree))
        clean = None if collisions is None else max(0, min([n] + list(collisions)) - 1)
        if clean is None:
            head = collision_free_prefix(parsed.tree)
            if head is not None:
                clean = max(0, head - 1)
    return {"valid_length": valid, "collision_free_length": clean,
            "parse_error": parsed.error, "collision_indices": collisions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = read_jsonl(args.predictions)
    rows = []
    from bricknet import parse_sample
    for record in records:
        prefix = record["prefix"]
        parsed = parse_sample(prefix)
        if parsed.error is not None or len(parsed.tree.parts) != 1:
            parser.error("Independent-generation prefixes must contain exactly one valid starting brick")
        if not isinstance(record.get("samples"), list) or not record["samples"]:
            parser.error("Each prediction record needs a nonempty samples list")
        for sample in record["samples"]:
            text = sample["text"] if isinstance(sample, dict) else sample
            rows.append({"id": record["id"], **score(prefix + text)})
    checked = [r["collision_free_length"] for r in rows if r["collision_free_length"] is not None]
    result = {"given_bricks": 1, "max_new_bricks": 99, "samples": len(rows),
              "mean_valid_length": mean(r["valid_length"] for r in rows),
              "mean_collision_free_length": mean(checked) if checked else None,
              "collision_coverage": len(checked), "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Mean new valid bricks: {result['mean_valid_length']:.2f} ({len(rows)} samples)")


if __name__ == "__main__":
    main()

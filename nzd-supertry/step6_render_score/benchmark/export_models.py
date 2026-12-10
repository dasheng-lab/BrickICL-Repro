"""Step 1 of the benchmark: write the LDraw models to score, and the captions to score them against.

Each chosen test row becomes five models (see common/assemble.py): context, reference, and the completion of
each of the three trained models. A model's completion is its FIRST sample, so nothing is cherry-picked.
The caption is the val caption of the row's source model.

Writes into --out:

  ldr/<variant>__<case>.ldr      one model, e.g. masked__17-0.ldr
  prompts.jsonl                  one line per model: id (= the file stem), caption, and the row's metadata.
                                 The official scorers read `id` and `caption`; line order is the prompt order.

Usage (repo root, bricknet env):
  python nzd-supertry/step6_render_score/benchmark/export_models.py runs/nzd-supertry/eval_v2
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.assemble import (  # noqa: E402
    MODELS, VARIANTS, case_id, ldr_lines, load_captions, load_eval, variant_text, write_ldr,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir", type=Path, help="step 5 output: test.jsonl and <model>.jsonl")
    ap.add_argument("--out", type=Path, default=Path("runs/nzd-supertry/render_score"))
    ap.add_argument("--rows", choices=("all", "first"), default="all",
                    help="all test rows, or only the first row of each val model")
    ap.add_argument("--limit", type=int, help="first N rows only, for a smoke test")
    args = ap.parse_args()

    test, runs = load_eval(args.eval_dir)
    captions = load_captions()
    pairs, seen = [], set()
    for pair, row in test.items():
        if args.rows == "first" and row["source"] in seen:
            continue
        seen.add(row["source"])
        pairs.append(pair)
    pairs = pairs[: args.limit]

    (args.out / "ldr").mkdir(parents=True, exist_ok=True)
    n_empty = 0
    with open(args.out / "prompts.jsonl", "w") as f:
        for pair in pairs:
            row, cid = test[pair], case_id(pair)
            for v in VARIANTS:
                lines = ldr_lines(variant_text(row, v, runs.get(v, {}).get(pair), 0))
                n_added = len(lines) - row["n_prefix"]
                n_empty += v in MODELS and n_added <= 0
                key = f"{v}__{cid}"
                write_ldr(args.out / "ldr" / f"{key}.ldr", lines, f"{key}: val model {row['source']}")
                f.write(json.dumps({
                    "id": key, "caption": captions[row["source"]], "variant": v, "case": cid, "source": row["source"],
                    "k": row["k"], "n_prefix": row["n_prefix"], "jump": row["jump"], "parts": len(lines),
                }) + "\n")
    print(f"{len(pairs)} rows from {len(seen if args.rows == 'first' else {test[p]['source'] for p in pairs})} val models "
          f"-> {len(pairs) * len(VARIANTS)} models in {args.out / 'ldr'}")
    print(f"completions that added no parsable part (rendered as the context alone): {n_empty}")


if __name__ == "__main__":
    main()

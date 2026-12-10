"""Step 3 of the benchmark: pack the rendered views into the tar shards the official scorers read.

The scorers (baseline/bricknet/BrickNet/eval/*.py) take a directory of *.tar files whose members are named
<id>/<id>_0000.png ... <id>_0007.png, where <id> is the `id` of a line of prompts.jsonl.

Usage (repo root):
  python nzd-supertry/step6_render_score/benchmark/pack_shards.py runs/nzd-supertry/render_score
"""

import argparse
import json
import tarfile
from pathlib import Path

VIEWS = 8


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="reads prompts.jsonl and views/, writes shards/")
    ap.add_argument("--per-shard", type=int, default=1000, help="prompts per tar file")
    args = ap.parse_args()

    ids = [json.loads(line)["id"] for line in open(args.out / "prompts.jsonl")]
    shards = args.out / "shards"
    shards.mkdir(exist_ok=True)
    for old in shards.glob("*.tar"):
        old.unlink()
    for s in range(0, len(ids), args.per_shard):
        with tarfile.open(shards / f"shard_{s // args.per_shard:04d}.tar", "w") as tar:
            for key in ids[s : s + args.per_shard]:
                pngs = sorted((args.out / "views" / key).glob("*.png"))
                assert len(pngs) == VIEWS, f"{key}: {len(pngs)} views, expected {VIEWS}"
                for v, png in enumerate(pngs):
                    tar.add(png, arcname=f"{key}/{key}_{v:04d}.png")
    print(f"{len(ids)} prompts -> {len(list(shards.glob('*.tar')))} shards in {shards}")


if __name__ == "__main__":
    main()

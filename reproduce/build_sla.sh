#!/usr/bin/env bash
set -euo pipefail

project=${BRICKICL_PROJECT:-/root/brickICL}
repro=${BRICKICL_REPRO:-/root/brickicl-recovery-20261201/BrickICL-Repro-6babc669ecad0e8ed8fd91c629a6ab701bb32921}
python=${BRICKICL_PYTHON:-$project/.env/bricknet/bin/python}
work=${1:-$project/runs/restored_sla_20261201}
export BRICKNET_DATA=${BRICKNET_DATA:-$project/baseline/bricknet/data}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
number_of_workers=${SLA_WORKERS:-8}
scripts="$repro/scripts/train/assembly_order/data_construction"
test -s "$BRICKNET_DATA/dataset/sft.npz.xz"
test -d "$BRICKNET_DATA/cvx"
test -s "$scripts/build_data.py"
"$python" -c 'import bricknet, pybullet; print("BrickNet and Bullet are available")'
mkdir -p "$work"
if test -s "$work/verified.json"; then
    cat "$work/verified.json"
    exit 0
fi
test ! -e "$work/sft_train_v2"
test ! -e "$work/sft_dev_v2"
test ! -e "$work/train.partial"
test ! -e "$work/dev.partial"
"$python" "$scripts/build_data.py" --split sft --seed 0 --models 10000 --offset 0 --workers "$number_of_workers" --out "$work/train.partial"
"$python" "$scripts/build_data.py" --split sft --seed 0 --models 300 --offset 10000 --workers "$number_of_workers" --out "$work/dev.partial"
"$python" "$scripts/verify_data.py" "$work/train.partial" "$work/dev.partial" --no-tokens
"$python" - "$work" <<'PY'
import json
import sys
from pathlib import Path

work = Path(sys.argv[1])
train = json.loads((work / "train.partial/stats.json").read_text())
dev = json.loads((work / "dev.partial/stats.json").read_text())
counts = (train["pairs"], dev["pairs"])
if counts != (70722, 2133):
    raise SystemExit(f"Rebuilt rows {counts} differ from the archived counts (70722, 2133)")
if set(train["sources"]) & set(dev["sources"]):
    raise SystemExit("Train and dev contain common SFT source identifiers")
(work / "train.partial").rename(work / "sft_train_v2")
(work / "dev.partial").rename(work / "sft_dev_v2")
report = {"train_pairs": counts[0], "dev_pairs": counts[1], "seed": 0,
          "source_ids_disjoint": True, "tokenizer_check": "pending"}
(work / "verified.json").write_text(json.dumps(report, indent=2) + "\n")
print(report)
PY

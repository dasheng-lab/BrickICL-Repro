#!/usr/bin/env bash
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
source "$scripts/activate.sh"

archive="$BRICKICL_RECOVERY/historical/previous/outputs/Structural-20261114"
preparation="$BRICKICL_REPRO/scripts/train/rma/preparation"
workspace=${1:-$BRICKICL_PROJECT/runs/restored_paper_rma_20261201}
export PYTHONPATH="$BRICKICL_PROJECT:$preparation${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
workers=${RMA_WORKERS:-8}
test -s "$archive/DATA_READY.json"
test -s "$archive/screened_bases.json"
test -s "$BRICKNET_DATA/dataset/pt.npz.xz"
test -s "$BRICKNET_DATA/dataset/sft.npz.xz"
"$BRICKICL_PYTHON" -c 'import bricknet, networkx, pybullet; from transformers import AutoTokenizer; AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)'
mkdir -p "$workspace"
cd "$workspace"
legacy=runs/structural_20261114
mkdir -p "$legacy" runs/posttrain_icl_v2 baseline/bricknet
if ! test -e baseline/bricknet/data; then
    ln -s "$BRICKNET_DATA" baseline/bricknet/data
fi
for name in factory.py build_structures.py assemble.py prepare_training.py screened_bases.json; do
    if ! test -e "$legacy/$name"; then
        cp "$archive/$name" "$legacy/$name"
    fi
    cmp "$archive/$name" "$legacy/$name"
done
for pool in sft pt; do
    "$BRICKICL_PYTHON" -u "$legacy/build_structures.py" --pool "$pool" --workers "$workers"
done
"$BRICKICL_PYTHON" - "$archive/DATA_READY.json" "$legacy" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

expected = json.loads(Path(sys.argv[1]).read_text())["source_sha256"]
legacy = Path(sys.argv[2])
result = {}
for relative, prior in sorted(expected.items()):
    with (legacy / relative).open("rb") as stream:
        result[relative] = hashlib.file_digest(stream, "sha256").hexdigest() == prior
print(json.dumps(result, indent=2))
if not all(result.values()):
    raise SystemExit("The reconstructed RMA pool differs from the archived split; inspect before using it.")
PY
"$BRICKICL_PYTHON" -u "$legacy/assemble.py"
"$BRICKICL_PYTHON" -u "$legacy/prepare_training.py"
"$BRICKICL_PYTHON" - "$archive/DATA_READY.json" "$legacy/DATA_READY.json" <<'PY'
import json
import sys
from pathlib import Path

old, new = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
keys = ("source_sha256", "rows_per_arm", "counts", "selection",
        "cross_split_family_overlap", "cross_split_geometry_overlap")
if any(old[key] != new[key] for key in keys):
    raise SystemExit("The tokenized dataset differs from the archived RMA manifest.")
print("Rebuilt RMA input files and tokenized split statistics match the archived run.")
PY

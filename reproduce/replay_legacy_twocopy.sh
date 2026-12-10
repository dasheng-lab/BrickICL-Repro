#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/activate.sh"
size=${1:?Expected 0.6B, 1.7B or 4B}
gpu=${2:?Expected a GPU index}
[[ "$size" =~ ^(0\.6B|1\.7B|4B)$ && "$gpu" =~ ^[0-7]$ ]]

cd "$BRICKICL_PROJECT"
export PYTHONPATH="$BRICKICL_PROJECT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="$gpu"
umask 077
out="$BRICKICL_PROJECT/runs/restored_legacy_viewer_inputs/twocopy"
lanes="$BRICKICL_PROJECT/runs/recovery_gpu_lanes_20261201"
inputs="$out/matched.jsonl"
mkdir -p "$out"
test -s "$inputs"
"$BRICKICL_PYTHON" - "$inputs" <<'PY'
from collections import Counter
import json,sys
with open(sys.argv[1]) as f:
    rows=list(map(json.loads,f))
assert len(rows)==54 and len({r['source'] for r in rows})==18
assert set(Counter(r['condition'] for r in rows).values())=={18}
assert all(r['demo_text']==r['query_prefix']+r['target_'+r['expected']] for r in rows)
PY
if [[ "$size" != 0.6B ]]; then
    until test -s "$out/weights-$size.json"; do sleep 30; done
fi
exec 8>"$lanes/gpu-$gpu.lock"
flock 8
while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) >= 256 )); do sleep 20; done
"$BRICKICL_PYTHON" -u -m brickicl.eval.eval_matched --data "$inputs" --out "$out/matched.$size.jsonl" \
    --model "Qwen/Qwen3-$size" --lora "kulits/BrickNet-$size-PT" --n 8 --token-budget 180000
test "$(wc -l < "$out/matched.$size.jsonl")" -eq 54
touch "$out/replayed-$size.ready"
(
    exec 9>"$out/catalog.lock"
    flock 9
    results=()
    for model in 0.6B 1.7B 4B; do
        if test -e "$out/replayed-$model.ready"; then results+=("$out/matched.$model.jsonl"); fi
    done
    "$BRICKICL_PYTHON" "$BRICKICL_RECOVERY/viewer_rebuild_inputs/rebuild_twocopy_viewer.py" "$inputs" \
        "$BRICKICL_PROJECT/runs/restored_legacy_viewer" --results "${results[@]}"
)

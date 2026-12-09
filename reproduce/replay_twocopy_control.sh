#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/activate.sh"
cd "$BRICKICL_PROJECT"
export PYTHONPATH="$BRICKICL_PROJECT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
umask 077
out="$BRICKICL_PROJECT/runs/restored_legacy_viewer_inputs/twocopy"
lanes="$BRICKICL_PROJECT/runs/recovery_gpu_lanes_20261201"
gpu=${1:?GPU index required}
[[ "$gpu" =~ ^[0-7]$ ]]
exec 9>"$out/control.lock"
flock -n 9

"$BRICKICL_PYTHON" - "$out/matched.jsonl" "$out/matched.nodemo.jsonl" <<'PY'
import json
import sys
from pathlib import Path

matched, control = map(Path, sys.argv[1:])
rows = [json.loads(line) for line in matched.read_text().splitlines()]
assert len(rows) == 54 and len({r["source"] for r in rows}) == 18
keys = {(r["pair"], r["condition"]) for r in rows}
assert len(keys) == 54 and {key[1] for key in keys} == {"original", "stretched", "ablated"}
# Match build_matched.py's original control construction, retaining the same first brick.
data = "".join(json.dumps(row | {"demo_text": "", "prompt": row["query_prefix"]}) + "\n" for row in rows)
if control.exists():
    assert control.read_text() == data
else:
    tmp = control.with_suffix(".tmp")
    tmp.write_text(data)
    tmp.replace(control)
print("Verified 54 matched first-brick control inputs")
PY
if [[ ${2:-} == --prepare ]]; then exit 0; fi

test -s "$out/weights-4B.json"
echo "Waiting for the 1.7B matched replay on GPU $gpu"
until test -f "$out/replayed-1.7B.ready"; do
    replay_pid="$BRICKICL_RECOVERY/viewer-twocopy-1.7B.pid"
    if [[ -s "$replay_pid" ]] && ! kill -0 "$(cat "$replay_pid")" 2>/dev/null; then
        echo "The 1.7B replay exited before completing" >&2
        exit 1
    fi
    sleep 30
done
exec 8>"$lanes/gpu-$gpu.lock"
flock 8
while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) >= 256 )); do sleep 20; done
export CUDA_VISIBLE_DEVICES="$gpu"
options=(
    --data "$out/matched.nodemo.jsonl"
    --out "$out/matched.nodemo.4B.jsonl"
    --model Qwen/Qwen3-4B
    --lora kulits/BrickNet-4B-PT
    --n 8 --token-budget 180000
)
"$BRICKICL_PYTHON" -u -m brickicl.eval.eval_matched "${options[@]}"
test "$(wc -l < "$out/matched.nodemo.4B.jsonl")" -eq 54
exec 8>&-
export CUDA_VISIBLE_DEVICES=
score_options=(
    --old-data "$out/stretch.jsonl"
    --matched-data "$out/matched.jsonl"
    --matched "$out/matched.4B.jsonl"
    --no-demo-data "$out/matched.nodemo.jsonl"
    --no-demo "$out/matched.nodemo.4B.jsonl"
    --json-output "$out/4B-control-metrics.json.tmp"
)
"$BRICKICL_PYTHON" -u -m brickicl.eval.score_matched "${score_options[@]}" >"$out/4B-control-report.txt.tmp"
mv "$out/4B-control-metrics.json.tmp" "$out/4B-control-metrics.json"
mv "$out/4B-control-report.txt.tmp" "$out/4B-control-report.txt"
cat "$out/4B-control-report.txt"

#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/activate.sh"
arm=${1:?Expected frozen_sft, post_sft or fullg_sft}

project=$BRICKICL_PROJECT
rma="$project/runs/restored_paper_rma_20261201/runs/structural_20261114"
twocopy="$project/runs/restored_legacy_viewer_inputs/twocopy"
lanes="$project/runs/recovery_gpu_lanes_20261201"
state="$project/runs/restored_sft_recovery_20261202"
pt="$project/models/BrickNet-0.6B-PT"
export PYTHONPATH="$project" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
umask 077
cd "$project"
case "$arm" in
    frozen_sft) run=;;
    post_sft) run=SFT_M;;
    fullg_sft) run=SFT_G;;
    *) echo "Unknown SFT arm: $arm" >&2; exit 2;;
esac
sft=$("$BRICKICL_PYTHON" - "$twocopy/weights-0.6B-SFT.json" <<'PY'
import json
import sys
from pathlib import Path

[source] = json.loads(Path(sys.argv[1]).read_text())["models"]
assert source["repo"] == "kulits/BrickNet-0.6B-SFT"
snapshot = Path(source["snapshot"]).resolve(strict=True)
assert snapshot.name == source["revision"]
assert (snapshot / "adapter_model.safetensors").stat().st_size > 0
assert (snapshot / "adapter_config.json").is_file()
print(snapshot)
PY
)
test -s "$pt/adapter_model.safetensors"
if [[ -n "$run" ]]; then
    test -s "$rma/training/$run/config.json"
    test -s "$rma/cache/$run/READY.json"
    test -s "$rma/SFT_schedule.jsonl"
fi
if [[ ${2:-} == --check ]]; then
    echo "$arm inputs available"
    exit 0
fi

mkdir -p "$state"
exec 9>"$state/$arm.lock"
flock -n 9
status() {
    printf '%s %s GPU=%s\n' "$(date -u +%FT%TZ)" "$1" "${gpu:--}" > "$state/$arm.status.tmp"
    mv "$state/$arm.status.tmp" "$state/$arm.status"
    cat "$state/$arm.status"
}
trap 'result=$?; if (( result != 0 )); then status "failed (exit $result)"; fi' EXIT
eval_path="$project/runs/restored_paper_eval/${arm}_dfs_64/results/$arm"
if [[ -s "$eval_path/VERIFIED.json" && -s "$eval_path/teacher_forced_dlo.csv" ]]; then
    status completed
    exit 0
fi
status waiting_for_gpu
while true; do
    for gpu in 0 1 2 3 4 5 6 7; do
        exec 8>"$lanes/gpu-$gpu.lock"
        if flock -n 8; then
            used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
            if [[ "$used" =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] && (( used < 256 )); then
                break 2
            fi
        fi
        exec 8>&-
    done
    sleep 20
done
export CUDA_VISIBLE_DEVICES="$gpu"
adapters=(--adapter "$pt" --adapter "$sft")
if [[ -n "$run" ]]; then
    status training
    "$BRICKICL_PYTHON" -u "$rma/train.py" --config "$rma/training/$run/config.json" --resume
    adapters+=(--adapter "$rma/training/$run/checkpoint-000250")
fi
status evaluating_first_brick
"$BRICKICL_PYTHON" -u "$here/run_paper_eval.py" "$arm" "${adapters[@]}"
test -s "$eval_path/VERIFIED.json"
test -s "$eval_path/teacher_forced_dlo.csv"
status completed

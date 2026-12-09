#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/activate.sh"
if [[ $# -ne 3 || ! "$1" =~ ^(plain|masked)$ || ! "$2" =~ ^[0-7]$ || ! "$3" =~ ^(smoke|full)$ ]]; then
    echo "Usage: bash train_sla.sh plain|masked GPU_INDEX smoke|full" >&2
    exit 2
fi
arm=$1
gpu=$2
mode=$3
pool="$BRICKICL_PROJECT/runs/restored_sla_20261201"
root="$BRICKICL_PROJECT/runs/restored_sla_training_20261201"
output="$root/$mode/$arm"
test -s "$pool/verified.json"
test -s "$BRICKNET_REPO/scripts/train.py"
"$BRICKICL_PYTHON" -c 'from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss; from transformers import Trainer'
mkdir -p "$root"
exec 8>"$root/gpu-$gpu.lock"
flock -n 8
used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')
test "$used" -lt 256
test ! -e "$output"
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$BRICKICL_REPRO/src${PYTHONPATH:+:$PYTHONPATH}"
train="$pool/sft_train_v2"
dev="$pool/sft_dev_v2"
extra=()
if [[ "$mode" == smoke ]]; then
    train="$root/smoke-data/$arm/train"
    dev="$root/smoke-data/$arm/dev"
    mkdir -p "$train" "$dev"
    head -64 "$pool/sft_train_v2/$arm.jsonl" > "$train/$arm.jsonl"
    head -16 "$pool/sft_dev_v2/$arm.jsonl" > "$dev/$arm.jsonl"
    extra=(--max-steps 2 --eval-every 1)
else
    test -s "$root/smoke/masked/summary.json"
    "$BRICKICL_PYTHON" -c 'import json,sys; row=json.load(open(sys.argv[1])); assert row["tokenizer_check"]=="passed"' "$pool/verified.json"
fi
cd "$BRICKICL_REPRO"
"$BRICKICL_PYTHON" -u scripts/train/assembly_order/training/train.py \
    --arm "$arm" --output "$output" --data "$train" --dev "$dev" \
    --seed 0 --epochs 1 --lr 0.0001 --warmup-frac 0.05 --micro-batch 8 "${extra[@]}"

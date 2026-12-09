#!/usr/bin/env bash
# Step 6: train every arm of a round on its data, one after the other with identical settings.
# Needs the GPU (about 1.2 h per arm on the H20); ask before starting.
#   ROUND=r1 setsid nohup bash step6_train_rft/run_train.sh > logs/r1_train.log 2>&1 < /dev/null &
# ROUND   round directory under runs/                         default r1
# ARMS    data directories under runs/<ROUND>/data/ to train   default "control rft_exact rft_threshold"
# START   adapters merged before training, space separated    default official PT + round-1 masked checkpoint-2000
# DEV     dev jsonl for the loss curve                        default $NZD_RUNS/sft_dev_v2/masked.jsonl
# A finished arm (summary.json) is skipped; an interrupted one resumes from its last checkpoint.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
ROUND=${ROUND:-r1}
D=$RUNS/$ROUND
START=${START:-"kulits/BrickNet-0.6B-PT $NZD_RUNS/train_v2/masked/checkpoint-2000"}
DEV=${DEV:-$NZD_RUNS/sft_dev_v2/masked.jsonl}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
start_args=(); for a in $START; do start_args+=(--pt-adapter "$a"); done
for arm in ${ARMS:-control rft_exact rft_threshold}; do
    out=$D/train/$arm
    if [ -s "$out/summary.json" ]; then echo "=== $arm: already trained"; continue; fi
    python step5_data/verify_data.py "$D/data/$arm" --dev-pool "$(dirname "$DEV")"
    resume=(); ls -d "$out"/checkpoint-* > /dev/null 2>&1 && resume=(--resume)
    echo "=== $(date '+%F %T') $arm -> $out ${resume[*]:-}"
    python step6_train_rft/train.py --data "$D/data/$arm/masked.jsonl" --dev "$DEV" --output "$out" \
        "${start_args[@]}" --eval-every "${EVAL_EVERY:-250}" ${resume[@]+"${resume[@]}"} ${TRAIN_ARGS:-}
done
echo "=== $(date '+%F %T') all arms done"

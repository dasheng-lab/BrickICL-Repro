#!/usr/bin/env bash
# Step 8: DPO from the chosen RFT checkpoint on the pairs of the same samples. Needs the GPU; ask before starting.
#   ROUND=r1 FROM=rft_exact setsid nohup bash step8_dpo/run_dpo.sh > logs/r1_dpo.log 2>&1 < /dev/null &
# FROM    the arm to start from (its dev-chosen checkpoint, runs/<ROUND>/eval/dev/<FROM>/best.json)
# START   adapters below it                                default official PT + round-1 masked checkpoint-2000
# Then evaluate with step 7: ARMS=dpo START="<START> <FROM checkpoint>" bash step7_eval/run_eval.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
ROUND=${ROUND:-r1}
D=$RUNS/$ROUND
FROM=${FROM:-rft_exact}
START=${START:-"kulits/BrickNet-0.6B-PT $NZD_RUNS/train_v2/masked/checkpoint-2000"}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
best=$(python -c "import json; print(json.load(open('$D/eval/dev/$FROM/best.json'))['best']['step'])")
start_args=(); for a in $START "$D/train/$FROM/checkpoint-$best"; do start_args+=(--start "$a"); done
out=$D/train/dpo
[ -s "$out/summary.json" ] && { echo "=== dpo: already trained"; exit 0; }
echo "=== $(date '+%F %T') dpo from $FROM checkpoint $best -> $out"
python step8_dpo/train_dpo.py --pairs "$D/data/dpo/pairs.jsonl" --output "$out" "${start_args[@]}" ${DPO_ARGS:-}
echo "=== $(date '+%F %T') dpo done; evaluate with:"
echo "    ROUND=$ROUND ARMS=dpo START=\"$START $D/train/$FROM/checkpoint-$best\" bash step7_eval/run_eval.sh"

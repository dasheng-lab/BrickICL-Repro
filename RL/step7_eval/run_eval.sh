#!/usr/bin/env bash
# Step 7: choose each arm's checkpoint on the dev test, then evaluate it on val exactly as nzd-supertry did for the
# start model, and write the comparison. Needs the GPU; ask before starting.
#   ROUND=r1 setsid nohup bash step7_eval/run_eval.sh > logs/r1_eval.log 2>&1 < /dev/null &
# ROUND ARMS START GPU as in step6_train_rft/run_train.sh.
# CKPT_EVERY  dev-test only checkpoints whose step is a multiple of this, plus the last   default 500
# STAGES      any of: dev val report                                                     default all three
# SELECT_ARGS extra arguments for select_checkpoint.py; GRPO v2: "--beta 2 --fail -0.1"   default none (F1)
# Finished outputs are skipped, so the script can be started again.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
ROUND=${ROUND:-r1}
D=$RUNS/$ROUND
ARMS=${ARMS:-control rft_exact rft_threshold}
START=${START:-"kulits/BrickNet-0.6B-PT $NZD_RUNS/train_v2/masked/checkpoint-2000"}
DEV_TEST=${DEV_TEST:-$RUNS/dev_test/test.jsonl}
CKPT_EVERY=${CKPT_EVERY:-500}
STAGES=${STAGES:-dev val report}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
EVAL_FREE=$SRC/nzd-supertry/step11_report_metrics/eval_free.py
EVAL_FORCED=$SRC/nzd-supertry/step5_eval/eval_completion.py
GENERATE=$SRC/baseline/bricknet/BrickNet/scripts/generate.py
LOGODDS_PAIRS=$NZD_RUNS/report_metrics/logodds/pairs.jsonl   # built by step 11's build_pairs.py; read only

loras() {  # loras <checkpoint dir>: the --lora arguments of the start plus that checkpoint
    LORAS=(); for a in $START; do LORAS+=(--lora "$a"); done; LORAS+=(--lora "$1")
}
has() { case " $STAGES " in *" $1 "*) return 0 ;; esac; return 1; }

for arm in $ARMS; do
    T=$D/train/$arm
    [ -s "$T/summary.json" ] || { echo "=== $arm: not trained, skipped"; continue; }
    if has dev && ls "$T"/dev/step-*.jsonl > /dev/null 2>&1; then
        # GRPO (step 9) already sampled the dev test at every checkpoint (vLLM, same protocol): use those
        mkdir -p "$D/eval/dev/$arm"
        cp "$T"/dev/step-*.jsonl "$D/eval/dev/$arm/"
        python step7_eval/select_checkpoint.py "$D/eval/dev/$arm" ${SELECT_ARGS:-}
    elif has dev; then
        mkdir -p "$D/eval/dev/$arm"
        steps=$(ls -d "$T"/checkpoint-* | sed 's/.*checkpoint-//' | sort -n)
        last=$(echo "$steps" | tail -1)
        for s in $steps; do
            [ $((s % CKPT_EVERY)) -eq 0 ] || [ "$s" = "$last" ] || continue
            f=$D/eval/dev/$arm/step-$s.jsonl
            [ -s "$f" ] && continue
            echo "=== $(date '+%F %T') dev: $arm step $s"
            loras "$T/checkpoint-$s"
            python "$EVAL_FREE" --name "$arm-$s" --data "$DEV_TEST" --out "$f" --n 4 "${LORAS[@]}"
        done
        python step7_eval/select_checkpoint.py "$D/eval/dev/$arm"
    fi
    if has val; then
        best=$(python -c "import json; print(json.load(open('$D/eval/dev/$arm/best.json'))['best']['step'])")
        loras "$T/checkpoint-$best"
        echo "=== $(date '+%F %T') val: $arm checkpoint $best"
        f=$D/eval/val/forced/$arm.jsonl; mkdir -p "$(dirname "$f")"
        [ -s "$f" ] || python "$EVAL_FORCED" --name "$arm" --data "$NZD_RUNS/eval_v2/test.jsonl" --out "$f" --n 8 "${LORAS[@]}"
        for s in val repeat longleg; do
            f=$D/eval/val/free/$s/$arm.jsonl; mkdir -p "$(dirname "$f")"
            per=(); [ "$s" = val ] && per=(--per-model 1)  # as step 11: first item of every val model
            [ -s "$f" ] || python "$EVAL_FREE" --name "$arm" --data "$NZD_RUNS/eval_shared/$s/test.jsonl" --out "$f" \
                --n 4 "${per[@]}" "${LORAS[@]}"
        done
        f=$D/eval/val/scratch/$arm; mkdir -p "$(dirname "$f")"
        if [ ! -s "$f.scored.jsonl" ]; then
            python "$GENERATE" --model Qwen/Qwen3-0.6B "${LORAS[@]}" --output "$f.jsonl" --num_samples 64 \
                --batch_size 32 --seed 0 --top_k 20 --top_p 0.95
            python step4_sample/score_generation.py "$f.jsonl" "$f.scored.jsonl"
        fi
        # ΔL as step 11: teacher-forced log p of the long leg + EOS on nzd's 36 x 2 conditions x 4 walks pairs
        f=$D/eval/val/logodds/$arm.jsonl; mkdir -p "$(dirname "$f")"
        [ -s "$f" ] && [ "$(wc -l < "$f")" = "$(wc -l < "$LOGODDS_PAIRS")" ] || python "$EVAL_FORCED" --name "$arm" \
            --data "$LOGODDS_PAIRS" --out "$f" --n 0 "${LORAS[@]}"
        f=$D/eval/val/orders.$arm.txt
        # it opens its data by paths relative to nzd's repo root; write to .tmp so a failure leaves no empty file
        [ -s "$f" ] || { (cd "$SRC" && python nzd-supertry/step4_train/check_order_loss.py orders val "${LORAS[@]}") \
            > "$f.tmp" && mv "$f.tmp" "$f"; }
    fi
done
if has report; then
    python step7_eval/report.py --round "$D" --arms $ARMS | tee "$D/eval/report.md"
fi
echo "=== $(date '+%F %T') eval done"

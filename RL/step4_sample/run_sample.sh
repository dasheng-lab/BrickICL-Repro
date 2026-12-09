#!/usr/bin/env bash
# Step 4 (also used by step 3): sample and score completions of training prompts, shard by shard, then
# from-scratch samples. Restartable: finished shards (.done) and a finished generation file are skipped.
#   OUT=runs/r1/samples ROWS=15000 SHARDS=15 setsid nohup bash step4_sample/run_sample.sh > logs/r1_sample.log 2>&1 < /dev/null &
# Settings (environment):
#   OUT        output directory (required)
#   POOL       training pool              default $NZD_RUNS/sft_train_v2
#   LORAS      adapters, space separated  default the official PT + round-1 masked checkpoint-2000
#   ROWS N SHARDS SKIP_PAIRS   prompts in total, samples per prompt, shards, pairs to leave out (jsonl)
#   GEN_N      from-scratch samples (0: none)                default 512
#   GPU        CUDA device to use                           default 0
set -euo pipefail
source "$(dirname "$0")/../env.sh"
: "${OUT:?set OUT}"
POOL=${POOL:-$NZD_RUNS/sft_train_v2}
LORAS=${LORAS:-"kulits/BrickNet-0.6B-PT $NZD_RUNS/train_v2/masked/checkpoint-2000"}
ROWS=${ROWS:-2000}
N=${N:-16}
SHARDS=${SHARDS:-1}
GEN_N=${GEN_N:-512}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
lora_args=(); for l in $LORAS; do lora_args+=(--lora "$l"); done
skip=(); [ -n "${SKIP_PAIRS:-}" ] && skip=(--skip-pairs "$SKIP_PAIRS")
mkdir -p "$OUT/completion" "$OUT/generation"

for ((i = 0; i < SHARDS; i++)); do
    echo "=== $(date '+%F %T') completion shard $i/$SHARDS"
    python step4_sample/sample_shard.py --pool "$POOL" --rows "$ROWS" --n "$N" --shards "$SHARDS" --shard "$i" \
        "${lora_args[@]}" "${skip[@]}" --out "$OUT/completion" ${SAMPLE_ARGS:-}
done

if [ "$GEN_N" -gt 0 ] && [ ! -s "$OUT/generation/scored.jsonl" ]; then
    echo "=== $(date '+%F %T') from scratch: $GEN_N samples (official generate.py, free stop, nucleus)"
    python "$SRC/baseline/bricknet/BrickNet/scripts/generate.py" --model Qwen/Qwen3-0.6B "${lora_args[@]}" \
        --output "$OUT/generation/raw.jsonl" --num_samples "$GEN_N" --batch_size "${GEN_BS:-32}" --seed 0 \
        --top_k 20 --top_p 0.95
    nice -n 10 python step4_sample/score_generation.py "$OUT/generation/raw.jsonl" "$OUT/generation/scored.jsonl"
fi
echo "=== $(date '+%F %T') sampling done: $OUT"

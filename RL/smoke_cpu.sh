#!/usr/bin/env bash
# Smoke test of the whole pipeline at toy size. Writes only under runs/smoke/.
#   bash smoke_cpu.sh > logs/smoke_cpu.log 2>&1                  CPU only, lowest priority
#   DEVICE=cuda GPU=0 bash smoke_cpu.sh > logs/smoke_gpu.log 2>&1   same on the GPU, plus 5 steps of
#                                                                  step6_train_rft/train.py (Liger/Triton, GPU only)
set -euo pipefail
source "$(dirname "$0")/env.sh"
DEVICE=${DEVICE:-cpu}
if [ "$DEVICE" = cpu ]; then export CUDA_VISIBLE_DEVICES=""; else export CUDA_VISIBLE_DEVICES=${GPU:-0}; fi
export OMP_NUM_THREADS=${THREADS:-8} MKL_NUM_THREADS=${THREADS:-8}
S=$RUNS/smoke
rm -rf "$S"; mkdir -p "$S"
PT=kulits/BrickNet-0.6B-PT
CK=$NZD_RUNS/train_v2/masked/checkpoint-2000
N="nice -n 19"
for f in $(find . -path ./runs -prune -o -name "*.sh" -print); do bash -n "$f"; done; echo "shell syntax ok"

echo "=== $(date '+%T') step 2: dev test"
$N python step2_dev_test/make_dev_test.py "$NZD_RUNS/sft_dev_v2" --out "$S/dev_test/test.jsonl" --rows 50

echo "=== $(date '+%T') step 4: one shard, 3 prompts x 3 samples, |M| <= 2"
$N python step4_sample/sample_shard.py --pool "$NZD_RUNS/sft_train_v2" --rows 3 --max-k 2 --n 3 --lora $PT --lora $CK \
    --out "$S/samples/completion" --workers 2 --device $DEVICE
$N python step4_sample/sample_shard.py --pool "$NZD_RUNS/sft_train_v2" --rows 3 --max-k 2 --n 3 --lora $PT --lora $CK \
    --out "$S/samples/completion" --workers 2 --device $DEVICE   # second call: must skip (done)
echo "=== $(date '+%T') step 4: from scratch, 2 samples, 300 tokens"
mkdir -p "$S/samples/generation"   # generate.py does not create its output directory
$N python "$SRC/baseline/bricknet/BrickNet/scripts/generate.py" --model Qwen/Qwen3-0.6B --lora $PT --lora $CK \
    --output "$S/samples/generation/raw.jsonl" --num_samples 2 --batch_size 2 --seed 0 --top_k 20 --top_p 0.95 \
    --max_new_tokens 300 --dtype float32
$N python step4_sample/score_generation.py "$S/samples/generation/raw.jsonl" "$S/samples/generation/scored.jsonl" --workers 2

echo "=== $(date '+%T') step 3: stats"
$N python step3_pilot/pilot_stats.py "$S/samples" --json "$S/samples/stats.json"

echo "=== $(date '+%T') step 5: data (threshold 0 so that something is kept)"
$N python step5_data/build_rft.py --samples "$S/samples" --pool "$NZD_RUNS/sft_train_v2" --filter threshold --threshold 0 \
    --gen-frac 1 --out "$S/data/rft_threshold"
$N python step5_data/build_rft.py --samples "$S/samples" --pool "$NZD_RUNS/sft_train_v2" --filter threshold --threshold 0 \
    --gen-frac 1 --control --out "$S/data/control"
$N python step5_data/verify_data.py "$S/data/rft_threshold" --dev-pool "$NZD_RUNS/sft_dev_v2" --workers 2 || echo "(verify reported problems)"
$N python step5_data/verify_data.py "$S/data/control" --dev-pool "$NZD_RUNS/sft_dev_v2" --workers 2
$N python step5_data/build_dpo.py --samples "$S/samples" --out "$S/data/dpo" --min-chosen 0 --margin 0

if [ "$DEVICE" != cpu ]; then
    echo "=== $(date '+%T') step 6: train.py, 5 steps on the smoke RFT data"
    python step6_train_rft/train.py --data "$S/data/rft_threshold/masked.jsonl" --dev "$NZD_RUNS/sft_dev_v2/masked.jsonl" --dev-samples 20         --output "$S/train/rft" --pt-adapter $PT --pt-adapter $CK --max-steps 5 --eval-every 5 --micro-batch 2
    ls "$S/train/rft"
fi

echo "=== $(date '+%T') step 8: DPO, 2 steps on toy pairs (val samples, smoke only, deleted below)"
python - "$S/toy_pairs.jsonl" <<'EOF'
import json, sys, os
nzd = os.environ["NZD_RUNS"]
tests = {t["pair"]: t for t in map(json.loads, open(f"{nzd}/eval_shared/val/test.jsonl"))}
out = []
for r in map(json.loads, open(f"{nzd}/report_metrics/forced/val/masked.jsonl")):
    t = tests[r["pair"]]
    if t["k"] > 2 or len(t["prefix"]) > 1500:
        continue
    s = sorted(r["samples"], key=lambda s: -s["m_pose"])
    if s[0]["m_pose"] > s[-1]["m_pose"]:
        out.append({"pair": r["pair"], "source": r["source"], "k": t["k"], "jump": t["jump"], "prompt": t["prefix"],
                    "chosen": s[0]["text"], "rejected": s[-1]["text"], "r_chosen": 1, "r_rejected": 0})
    if len(out) == 6:
        break
open(sys.argv[1], "w").write("".join(json.dumps(p) + "\n" for p in out))
print(len(out), "toy pairs")
EOF
$N python step8_dpo/train_dpo.py --pairs "$S/toy_pairs.jsonl" --output "$S/train/dpo" --start $PT --start $CK \
    --batch 2 --micro-batch 1 --max-steps 2 --eval-every 2 --dev-frac 0.2 --device $DEVICE
ls "$S/train/dpo"

echo "=== $(date '+%T') step 7: checkpoint choice and report"
mkdir -p "$S/eval/dev/x"
cp "$NZD_RUNS/report_metrics/completion/val/masked.jsonl" "$S/eval/dev/x/step-1.jsonl"
$N python step7_eval/select_checkpoint.py "$S/eval/dev/x"
$N python step7_eval/report.py --round "$S" --arms none > "$S/report.md"; head -20 "$S/report.md"
rm -f "$S/toy_pairs.jsonl"
echo "=== $(date '+%T') smoke test passed"

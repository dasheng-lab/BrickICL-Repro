#!/usr/bin/env bash
# Can the post-trained models still do what BrickNet was built for, generating a LEGO model from nothing?
#
# For each of the five models (frozen, plain, masked, sunshq, sunshq_fullg; see step8_shared_test):
#   1. BrickNet's Table 2 protocol with the official generate.py: N unconditional samples in each sampling
#      mode, the end-of-sequence token suppressed until 100 parts, then `bricknet score`.
#        ns = nucleus (top-k 20, top-p 0.95), as = ancestral (no truncation)
#   2. N_FREE samples that stop on their own (nucleus), to look at and to count how large the models get.
#   3. For the teammate's two models: the loss on the shipped val walks (frozen, plain and masked have it from step 5).
# summarize.py then prints the comparison.
#
# Run on the GPU machine, detached:
#   nohup bash nzd-supertry/step9_generation/run_generation.sh > logs/nzd-supertry.generation.log 2>&1 < /dev/null &
# MODELS picks the models (default: all five), TAGS the settings (default: ns as free). A finished file is kept,
# so the script can be started again.
set -euo pipefail
source "$(dirname "$0")/../../brickicl/env.sh"
HERE=nzd-supertry/step9_generation
OUT=${OUT:-$RUNS/nzd-supertry/generation}
TRAIN=${TRAIN:-$RUNS/nzd-supertry/train_v2}
PT=${PT:-kulits/BrickNet-0.6B-PT}
SUNSHQ=${SUNSHQ:-/home/sunshq114514/brickICL/runs/bricknet_06_reference_last/PT/checkpoint-001750}
SUNSHQ_FULLG=${SUNSHQ_FULLG:-/home/sunshq114514/brickICL/runs/bricknet_06_fullg/PT/checkpoint-000500}
GENERATE=baseline/bricknet/BrickNet/scripts/generate.py
N=${N:-256}
N_FREE=${N_FREE:-64}
BS=${BS:-32}
mkdir -p "$OUT"

adapters() {  # the --lora arguments of one model
    ADAPTERS=(--lora "$PT")
    case "$1" in
        frozen) ;;
        sunshq) ADAPTERS+=(--lora "$SUNSHQ") ;;
        sunshq_fullg) ADAPTERS+=(--lora "$SUNSHQ_FULLG") ;;
        *) ADAPTERS+=(--lora "$TRAIN/$1/checkpoint-$(python -c "import json; print(json.load(open('$TRAIN/$1/summary.json'))['best_step'])")") ;;
    esac
}

sample() {  # sample <model> <tag> <n> <generate.py options...>
    local name=$1 tag=$2 n=$3 file=$OUT/$1.$2
    shift 3
    if [ -s "$file.scored.jsonl" ] && [ "$(wc -l < "$file.scored.jsonl")" = "$n" ]; then
        echo "=== $name / $tag: already done"
        return
    fi
    echo "=== $(date '+%F %T') $name / $tag: $n samples"
    python $GENERATE --model Qwen/Qwen3-0.6B "${ADAPTERS[@]}" --output "$file.jsonl" --num_samples "$n" --batch_size "$BS" --seed 0 "$@"
    python -m bricknet score "$file.jsonl" "$file.scored.jsonl" --workers 8
}

for name in ${MODELS:-frozen plain masked sunshq sunshq_fullg}; do
    adapters "$name"
    for tag in ${TAGS:-ns as free}; do
        case "$tag" in
            ns) sample "$name" ns "$N" --stop_after_newlines 199 --top_k 20 --top_p 0.95 ;;
            as) sample "$name" as "$N" --stop_after_newlines 199 --top_k 0 --top_p 1.0 ;;
            free) sample "$name" free "$N_FREE" --top_k 20 --top_p 0.95 ;;
        esac
    done
done

for name in sunshq sunshq_fullg; do
    [ -n "${TAGS:-}" ] && break                       # a partial run: samples only
    case " ${MODELS:-sunshq sunshq_fullg} " in *" $name "*) ;; *) continue ;; esac
    [ -s "$OUT/orders.$name.txt" ] && continue
    echo "=== $(date '+%F %T') loss on the shipped val walks: $name"
    adapters "$name"
    python nzd-supertry/step4_train/check_order_loss.py orders val "${ADAPTERS[@]}" | tee "$OUT/orders.$name.txt"
done

echo "=== $(date '+%F %T') summary"
python $HERE/summarize.py "$OUT" | tee "$OUT/report.md"
echo "=== $(date '+%F %T') generation done"

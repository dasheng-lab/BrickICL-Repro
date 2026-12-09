#!/usr/bin/env bash
# The whole benchmark, start to finish. Run setup_env.sh once before.
#
#   1. export_models.py   test rows -> LDraw models + prompts.jsonl
#   2. render_views.py    8 views per model, the official renderer with its defaults
#   3. pack_shards.py     views -> tar shards
#   4. the three official scorers, unmodified: baseline/bricknet/BrickNet/eval/{pe,siglip2,vqascore}.py
#   5. report.py          the tables -> $OUT/scores.md (copy it to results/ to keep it in git)
#
# Usage (repo root):  bash nzd-supertry/step6_render_score/benchmark/run_benchmark.sh
# Overridable:
#   EVAL     step 5 output                (runs/nzd-supertry/eval_v2)
#   OUT      working directory, not in git (runs/nzd-supertry/render_score)
#   ROWS     all | first                  (all)
#   LIMIT    first N rows only, for a smoke test or a calibration run
#   WORKERS  renders at the same time     (8)
#   CORES    CPU cores pinned to each render; set it when Cycles renders on the CPU
#   RENDER   extra bricknet-render options, e.g. "--device CPU --samples 64"
#   VENV     the virtualenv of setup_env.sh
# Every step skips what is already done, so the script can be started again after an interruption.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../../brickicl/env.sh"
VENV=${VENV:-$HOME/.venvs/render_score}
source "$VENV/bin/activate"

EVAL=${EVAL:-runs/nzd-supertry/eval_v2}
OUT=${OUT:-runs/nzd-supertry/render_score}
SCORERS=baseline/bricknet/BrickNet/eval

echo "== 1. export models"
[ -s "$OUT/prompts.jsonl" ] || python "$HERE/export_models.py" "$EVAL" --out "$OUT" --rows "${ROWS:-all}" ${LIMIT:+--limit "$LIMIT"}

echo "== 2. render 8 views per model"
# The renderer needs a few X11 libraries the container lacks; setup_env.sh puts them in $VENV/xlibs.
LD_LIBRARY_PATH="$VENV/xlibs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    python "$HERE/render_views.py" --workers "${WORKERS:-8}" ${CORES:+--cores "$CORES"} "$OUT" -- ${RENDER:-}

echo "== 3. pack shards"
python "$HERE/pack_shards.py" "$OUT"

echo "== 4. official scorers"
mkdir -p "$OUT/scores"
for s in pe siglip2 vqascore; do
    if [ -s "$OUT/scores/$s.jsonl" ] && [ "$(wc -l < "$OUT/scores/$s.jsonl")" = "$(wc -l < "$OUT/prompts.jsonl")" ]; then
        echo "-- $s: already scored"
        continue
    fi
    echo "-- $s"
    python "$SCORERS/$s.py" --images-dir "$OUT/shards" --captions-jsonl "$OUT/prompts.jsonl" --out "$OUT/scores/$s.jsonl"
done

echo "== 5. report"
python "$HERE/report.py" "$OUT" | tee "$OUT/scores.md"
echo "BENCHMARK DONE"

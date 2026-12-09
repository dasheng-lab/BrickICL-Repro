#!/usr/bin/env bash
# Step 3: 2,000 training prompts x 16 samples and 512 from-scratch samples, then the go / no-go report.
# Needs the GPU (about 2-3 h); ask before starting.
#   setsid nohup bash step3_pilot/run_pilot.sh > logs/pilot.log 2>&1 < /dev/null &
# POOL, LORAS, GPU as in step4_sample/run_sample.sh.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export OUT=${OUT:-$RUNS/pilot} ROWS=${ROWS:-2000} N=${N:-16} SHARDS=${SHARDS:-1} GEN_N=${GEN_N:-512}
bash step4_sample/run_sample.sh
python step3_pilot/pilot_stats.py "$OUT" --json "$OUT/stats.json" > "$OUT/report.md"
cat "$OUT/report.md"

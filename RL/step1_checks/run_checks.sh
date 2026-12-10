#!/usr/bin/env bash
# Step 1, CPU part: rewards reproduce step 11, and connectivity. Lowest priority, no GPU.
#   setsid nohup bash step1_checks/run_checks.sh > logs/checks.log 2>&1 < /dev/null &
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
W=${WORKERS:-8}
echo "=== $(date '+%F %T') rewards"
nice -n 19 python step1_checks/check_rewards.py --out "$RUNS/checks/rewards.json" --workers "$W"
echo "=== $(date '+%F %T') connectivity"
nice -n 19 python step1_checks/check_connectivity.py --out "$RUNS/checks/connectivity.json" --workers "$W"
echo "=== $(date '+%F %T') checks done"

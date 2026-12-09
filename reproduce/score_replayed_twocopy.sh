#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/activate.sh"
cd "$BRICKICL_PROJECT"
export PYTHONPATH="$BRICKICL_PROJECT" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
umask 077
out="$BRICKICL_PROJECT/runs/restored_legacy_viewer_inputs/twocopy"
exec 9>"$out/score.lock"
flock -n 9

while true; do
    completed=0
    for size in 0.6B 1.7B 4B; do
        [[ -f "$out/replayed-$size.ready" ]] || continue
        result="$out/matched.$size.jsonl"
        test "$(wc -l < "$result")" -eq 54
        if [[ ! -s "$out/scored.$size.json" || ! -s "$out/scored.$size.txt" ]]; then
            options=(
                --old-data "$out/stretch.jsonl"
                --matched-data "$out/matched.jsonl"
                --matched "$result"
                --json-output "$out/scored.$size.json.tmp"
            )
            "$BRICKICL_PYTHON" -u -m brickicl.eval.score_matched "${options[@]}" > "$out/scored.$size.txt.tmp"
            mv "$out/scored.$size.json.tmp" "$out/scored.$size.json"
            mv "$out/scored.$size.txt.tmp" "$out/scored.$size.txt"
            cat "$out/scored.$size.txt"
        fi
        completed=$((completed+1))
    done
    if (( completed == 3 )) || [[ ${1:-} != --wait ]]; then break; fi
    sleep 30
done

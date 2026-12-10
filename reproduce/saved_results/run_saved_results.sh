#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
python=${BRICKICL_PYTHON:-/root/brickICL/.env/bricknet/bin/python}
inputs=${1:-/root/brickicl-recovery-20261201/historical/previous/evaluation/p1_inputs.jsonl}
export MPLBACKEND=Agg
test -x "$python"
test -s "$inputs"
mkdir -p "$root"/{figures,generated,tables}
"$python" "$root/scripts/reproduce.py"
"$python" "$root/scripts/verify_and_plot.py" --dfs-inputs "$inputs"

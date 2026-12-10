#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/activate.sh"
export PYTHONPATH="$BRICKICL_PROJECT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
umask 077

arm=${1:?Specify setup, plain, masked, rma, official-setup, or official}
work="$BRICKICL_PROJECT/runs/restored_qwen_20261201"
order="$work/source/scripts/train/qwen/assembly_order"
base="$work/source/scripts/train/qwen/baseline"
rma="$BRICKICL_PROJECT/runs/restored_paper_rma_20261201/runs/structural_20261114"
rma_log="$BRICKICL_RECOVERY/paper-rma-rebuild.log"
source_qwen="$BRICKICL_REPRO/scripts/train/qwen"
mkdir -p "$work"

build_official() (
    grep -q 'Rebuilt RMA input files and tokenized split statistics match the archived run' "$rma_log"
    test -s "$BRICKNET_DATA/dataset/paths_pt.jsonl.xz"
    exec 9>"$work/official-setup.lock"
    flock 9
    "$BRICKICL_PYTHON" -u "$base/build_official.py"
)

case "$arm" in
  setup)
    mkdir -p "$order" "$base/training/Full_G" "$work/source/runs/assembly_order" "$work/source/data"
    for name in prepare.py build_data.py train.py bricknet_runtime.py data.py; do
        cp "$source_qwen/assembly_order/$name" "$order/$name"
    done
    for name in prepare.py build_official.py train.py bricknet_runtime.py data.py; do
        cp "$source_qwen/baseline/$name" "$base/$name"
    done
    ln -sfn "$BRICKICL_PROJECT/runs/restored_sla_20261201/sft_train_v2" "$work/source/runs/assembly_order/sft_train_v2"
    ln -sfn "$BRICKICL_PROJECT/runs/restored_sla_20261201/sft_dev_v2" "$work/source/runs/assembly_order/sft_dev_v2"
    ln -sfn "$BRICKICL_PROJECT/runs/restored_sla_training_20261201/full" "$work/source/runs/assembly_order/train_v2"
    ln -sfn "$BRICKNET_DATA" "$work/source/data/bricknet"
    ln -sfn "$rma" "$work/source/runs/structural_20261114"
    "$BRICKICL_PYTHON" - "$base" "$BRICKICL_PROJECT" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

base, project = map(Path, sys.argv[1:])
model = project / 'models/Qwen3-0.6B'
expected = 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
with (model / 'model.safetensors').open('rb') as f:
    assert hashlib.file_digest(f, 'sha256').hexdigest() == expected
provenance = {'verified': True, 'model_directory': str(model), 'base_model': 'Qwen/Qwen3-0.6B',
              'expected_model_sha256': expected, 'initial_adapters': [],
              'revision': 'c1899de289a04d12100db370d81485cdf75e47ca'}
(base / 'BASE_PROVENANCE.json').write_text(json.dumps(provenance, indent=2) + '\n')
cfg = {'mode': 'PT', 'size': '0.6B', 'initialization': 'RAW_QWEN3', 'initial_adapters': [],
       'gradient_checkpointing': True, 'lr': 2e-4, 'weight_decay': .01, 'warmup_ratio': .03,
       'micro_batch': 4, 'gradient_accumulation': 8, 'eval_steps': 250, 'save_steps': 250,
       'seed': 42, 'max_grad_norm': 1., 'max_length': 6400, 'draws': 70722, 'epochs': 1,
       'lora': {'rank': 64, 'alpha': 128, 'dropout': .05}, 'caption': None}
template = base / 'paired_order_template.json'
template.write_text(json.dumps(cfg, indent=2) + '\n')
dest = base / 'training/Full_G/config.json'
if not dest.exists():
    dest.write_bytes(template.read_bytes())
PY
    "$BRICKICL_PYTHON" -u "$order/build_data.py"
    ;;
  plain|masked)
    test -s "$order/DATA_READY.json"
    "$BRICKICL_PYTHON" -u "$order/train.py" --config "$order/training/$arm/config.json" --resume
    "$BRICKICL_PYTHON" -u "$BRICKICL_PROJECT/reproduce/run_paper_eval.py" "qwen_order_$arm" \
        --adapter "$order/training/$arm/checkpoint-002211"
    ;;
  rma)
    grep -q 'Rebuilt RMA input files and tokenized split statistics match the archived run' "$rma_log"
    "$BRICKICL_PYTHON" -u "$base/prepare.py"
    ;;
  official-setup)
    build_official
    ;;
  official)
    build_official
    "$BRICKICL_PYTHON" -u "$base/train.py" --config "$base/training/BrickNet/config.json" --resume
    "$BRICKICL_PYTHON" -u "$BRICKICL_PROJECT/reproduce/run_paper_eval.py" qwen_official \
        --adapter "$base/training/BrickNet/checkpoint-002188"
    ;;
  *) echo "Unknown arm: $arm" >&2; exit 2 ;;
esac

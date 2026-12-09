#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/activate.sh"
export SRC="$BRICKICL_PROJECT" PYTHONPATH="$BRICKICL_PROJECT:$BRICKICL_PROJECT/RL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export VLLM_WORKER_MULTIPROC_METHOD=spawn
umask 077

cd "$BRICKICL_PROJECT"
work="$BRICKICL_PROJECT/runs/restored_grpo_v21"
train="$BRICKICL_PROJECT/runs/restored_sla_20261201/sft_train_v2"
masked="$BRICKICL_PROJECT/runs/restored_sla_training_20261201/full/masked"
official="$BRICKICL_PROJECT/models/BrickNet-0.6B-PT"
vllm="$BRICKICL_PROJECT/.env/vllm/bin/python"
driver="$BRICKICL_PROJECT/RL/step9_grpo"
mkdir -p "$work"

if [[ ${1:-} == verify ]]; then
    "$BRICKICL_PYTHON" - "$work" "$train" "$driver" <<'PY'
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

work, train, driver = map(Path, sys.argv[1:])
project = driver.parents[1]
recipe = json.loads((project/'reproduce/grpo_v21_recipe.json').read_text())
for root, sources in ((driver.parent, recipe['code']), (project, recipe['external'])):
    for relative, expected in sources.items():
        assert hashlib.sha256((root/relative).read_bytes()).hexdigest() == expected, relative
spec = importlib.util.spec_from_file_location('grpo_v21', driver/'grpo.py')
grpo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grpo)
from common import sampling
from common.files import read_jsonl
from transformers import AutoTokenizer

args = recipe['args']
tok = AutoTokenizer.from_pretrained(str(project/'models/Qwen3-0.6B'), local_files_only=True)
def fits(r):
    return len(tok.encode(r['prefix'], add_special_tokens=False)) + grpo.cap_tokens(r['k'], args['extra_parts']) <= args['max_model_len']

fit_train = [r for r in grpo.first_part_all(sampling.prompts(train, max_k=args['max_k'], seed=args['seed'])) if fits(r)]
dev = grpo.first_part_all(read_jsonl(work/'dev/test.jsonl'))
stretch = grpo.give_first_part_pairs(read_jsonl(work/'stretch/dev.jsonl'))
assert all(map(fits, dev + stretch))
stats = {'train_prompts': len(fit_train), 'development_prompts': len(dev), 'stretch_dev_pairs': len(stretch)//2}
assert stats['train_prompts'] == recipe['historical_train_prompts_after_first_part'], stats
assert stats['development_prompts'] == recipe['historical_dev_prompts_after_first_part'], stats
assert stats['stretch_dev_pairs'] == recipe['historical_stretch_dev_pairs'], stats
source_sets = [{r['source'] for r in rows} for rows in (fit_train, dev, stretch)]
stats['train_dev_source_overlap'] = len(source_sets[0] & source_sets[1])
stats['train_stretched_dev_source_overlap'] = len(source_sets[0] & source_sets[2])
assert stats['train_dev_source_overlap'] == stats['train_stretched_dev_source_overlap'] == 0
cut = project / 'nzd-supertry/step5_eval/make_test.py'
stats['pool_cut_hash_matches_archive'] = hashlib.sha256(cut.read_bytes()).hexdigest() == (
    'cfd92ef35ce94baa5a661cdf0682d6b8b00dc140a47ee2e8d5f9ce445fa2dd1e'
)
print(json.dumps(stats, indent=2), flush=True)
(work/'verified_inputs.json.tmp').write_text(json.dumps(stats, indent=2) + '\n')
(work/'verified_inputs.json.tmp').replace(work/'verified_inputs.json')
PY
    exit
fi

test -s "$work/verified_inputs.json"
if [[ ${1:-} == smoke ]]; then
    test -s "$BRICKICL_PROJECT/.env/vllm/VLLM_VERIFIED.json"
    if ! test -s "$work/smoke_start/merge_check.json"; then
        CUDA_VISIBLE_DEVICES="" "$BRICKICL_PYTHON" -u "$driver/merge_start.py" --lora "$official" --out "$work/smoke_start" \
            --check --pool "$train"
    fi
    "$vllm" -u "$driver/grpo.py" --start "$work/smoke_start" --pool "$train" --dev "$work/dev/test.jsonl" \
        --out "$work/smoke_training" --steps 1 --gen-prompts 8 \
        --min-groups 2 --max-draws 2 --n 4 --dev-rows 8 --workers 4 --save-every 1 \
        --beta 2 --loss-norm batch --first-part --resume
    exit
fi

test -s "$masked/checkpoint-2000/adapter_model.safetensors"
(
    exec 9>"$work/merge_start.lock"
    flock 9
    if ! test -s "$work/start/merge_check.json"; then
        CUDA_VISIBLE_DEVICES="" "$BRICKICL_PYTHON" -u "$driver/merge_start.py" --lora "$official" --lora "$masked/checkpoint-2000" \
            --out "$work/start" --check --pool "$train"
    fi
)
if [[ ${1:-} == merge-start ]]; then
    exit
fi
"$vllm" -c 'import torch, transformers, vllm; assert vllm.__version__=="0.8.5.post1"; assert torch.cuda.is_available(); print(torch.__version__, transformers.__version__, vllm.__version__)'
"$vllm" -c 'import json,sys; assert json.load(open(sys.argv[1]))["rope_theta"]==1000000.; assert json.load(open(sys.argv[2]))["max_abs_logit_diff"]==0.' \
    "$work/start/config.json" "$work/start/merge_check.json"
"$vllm" -u "$driver/grpo.py" --start "$work/start" --pool "$train" --dev "$work/dev/test.jsonl" \
    --stretch-dev "$work/stretch/dev.jsonl" --out "$work/v21" --steps 400 --gen-prompts 64 \
    --min-groups 16 --max-draws 3 --n 16 --max-k 10 --extra-parts 4 --lr 2e-5 --warmup 10 \
    --kl .01 --max-grad-norm 1 --lora-r 32 --lora-alpha 32 --micro-tokens 32768 --logit-chunk 2048 \
    --save-every 50 --dev-n 4 --gpu-mem .3 --max-model-len 8192 --workers 16 --seed 0 \
    --beta 2 --fail-reward 0 --loss-norm batch --norm-tokens 70000 --stretch-frac .25 --first-part --resume
for layout in dfs frontier; do
    "$BRICKICL_PYTHON" -u reproduce/run_paper_eval.py grpo_pt --layout "$layout" \
        --adapter "$official" --adapter "$masked/checkpoint-2000" --adapter "$work/v21/checkpoint-400"
done

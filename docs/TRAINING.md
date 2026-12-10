# Training

Install `pip install -e ".[model,plots]"`, prepare the authorized data as described in [DATA.md](../DATA.md), and run commands from the repository root.

## Full-G and M-only

Four configuration templates cover BrickNet PT and raw Qwen initialization with Full-G or M-only supervision. All use aligned caches and a shared example order.

```bash
python scripts/train.py --config configs/training/bricknet-full-g.json --check
python scripts/train.py --config configs/training/bricknet-full-g.json
python scripts/train.py --config configs/training/bricknet-m-only.json
python scripts/train.py --config configs/training/qwen-full-g.json
python scripts/train.py --config configs/training/qwen-m-only.json
```

Edit `model`, `initial_adapters`, cache paths and `output_dir` for your installation. `--max-steps 1 --output runs/train-check` runs a short training check. Use `--resume` to continue an existing configuration.

Checkpoints include the adapter, optimizer/scheduler state and RNG state. Development loss selects `best.json`. Full-G trains on the full path; M-only masks the visible context. Both append EOS.

## Regularization, learning rate and curriculum

```bash
python scripts/sweep.py regularization --family qwen
python scripts/sweep.py learning_rate --family both
python scripts/sweep.py supervision --family both
```

These commands write explicit configurations under `runs/sweeps/`. Add `--run` to train the configurations sequentially on the selected CUDA device. Settings are in `configs/experiments.json`; the supervision study includes Full-G, M-only, interleaved 3:1 and staged 375G→125M training.

## Plain and SLA

Install the BrickNet source checkout for its training entry point:

```bash
git clone https://github.com/kulits/BrickNet.git ../BrickNet
export BRICKNET_REPO="$(realpath ../BrickNet)"
python scripts/train/assembly_order/training/train.py --arm plain \
    --data data/order/train --dev data/order/dev --output runs/plain
python scripts/train/assembly_order/training/train.py --arm masked \
    --data data/order/train --dev data/order/dev --output runs/sla
```

Use identical settings and paired source pools for the two orders.

## GRPO

The GRPO environment uses pinned vLLM dependencies:

```bash
bash scripts/train/grpo/runner/install_vllm_env.sh
```

Create a held-out completion development set and train from the PT plus SLA adapters:

```bash
python scripts/train/assembly_order/completion_evaluation/make_test.py \
    data/order/dev --out data/order/dev-completion.jsonl
START="kulits/BrickNet-0.6B-PT /path/to/sla/checkpoint" \
POOL="$PWD/data/order/train" DEV="$PWD/data/order/dev-completion.jsonl" \
GRPO_VALIDITY_WEIGHT=0.5 bash scripts/train/grpo/runner/run_grpo.sh
```

The launcher merges the starting adapters in the `bricknet` Conda environment and trains in the `vllm` environment. Install this project's dependencies in the merge environment, and set `BRICKNET_REPO` to the external source checkout. `BASE_MODEL` can select a local base model.

The reward is pose F-beta plus a weighted physical-validity fraction. The main setting uses beta=2, validity weight 0.5 and a supplied first target brick. The Python runner exposes beta, validity controls, group sampling and checkpoint intervals through `--help`; `GRPO_VALIDITY_WEIGHT` sets the validity coefficient.

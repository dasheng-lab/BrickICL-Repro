#!/usr/bin/env bash
# Source this from a shell before running the restored project commands.
export BRICKICL_PROJECT=${BRICKICL_PROJECT:-/2023533011/limzh/shensx/brickICL}
export BRICKICL_RECOVERY=${BRICKICL_RECOVERY:-/2023533011/limzh/shensx/recovery-20261207}
export BRICKICL_REPRO=${BRICKICL_REPRO:-/2023533011/limzh/shensx/repro}
export BRICKNET_DATA=${BRICKNET_DATA:-$BRICKICL_PROJECT/baseline/bricknet/data}
export BRICKNET_REPO=${BRICKNET_REPO:-$BRICKICL_PROJECT/baseline/bricknet/BrickNet}
export BRICKNET_BIN=${BRICKNET_BIN:-$BRICKICL_PROJECT/.conda/bin}
export BRICKICL_PYTHON=${BRICKICL_PYTHON:-$BRICKNET_BIN/python}
export HF_HOME=${HF_HOME:-/2023533011/limzh/shensx/cache/huggingface}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PATH="$BRICKNET_BIN:$PATH"

export TRITON_CACHE_DIR=/2023533011/limzh/shensx/cache/triton
export TORCH_HOME=/2023533011/limzh/shensx/cache/torch
export TORCHINDUCTOR_CACHE_DIR=/2023533011/limzh/shensx/cache/inductor

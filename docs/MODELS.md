# Models

`configs/models.json` records ordered adapter dependencies and SHA-256 checksums. A recipe stacks its adapters on the base model in the listed order.

```bash
python -m brickicl weights --list
```

The `bricknet_pt` recipe uses `Qwen/Qwen3-0.6B` and the released `kulits/BrickNet-0.6B-PT` adapter. These are resolved from local files when present, otherwise from Hugging Face.

For trained project adapters, use a local model directory matching the registry:

```text
model-root/
  models/
    Qwen3-0.6B/
    BrickNet-0.6B-PT/
    adapters/
      bricknet_rma_full_g/checkpoint-.../
      bricknet_sla/checkpoint-.../
      bricknet_grpo/checkpoint-.../
```

```bash
export BRICKICL_WEIGHTS_ROOT=/path/to/model-root
python -m brickicl weights --recipe bricknet_grpo --hash
python -m brickicl demo --generate --recipe bricknet_grpo
```

Each LoRA directory contains `adapter_config.json` and `adapter_model.safetensors`. The base model directory contains its model, config and tokenizer files. Custom model locations can also be supplied directly through repeated `--adapter` arguments, or through a separate registry selected with `BRICKICL_MODELS`.

Important recipe families include `bricknet_rma_full_g`, `bricknet_rma_m_only`, `bricknet_plain`, `bricknet_sla`, `bricknet_grpo`, the Qwen controls, regularization/learning-rate variants, and GRPO checkpoint ablations. Training writes new checkpoints to the configured output directory; pass those adapters directly or add them to your local registry.

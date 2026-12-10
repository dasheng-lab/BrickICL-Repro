<div align="center">

# BrickICL: Reference-Guided LEGO Assembly

Sixian Shen · Zidong Ning · Shengqing Sun · Junyang Wu

[Quick Start](#quick-start) | [Training](docs/TRAINING.md) | [Evaluation](eval/README.md) | [Data](DATA.md) | [BrickNet](https://github.com/kulits/BrickNet)

</div>

BrickICL studies how a model uses repeated structures in an assembly to complete a missing module, and how this ability relates to independent generation. It includes repeated-module augmentation (RMA), assembly ordering (Plain/SLA), Full-G and M-only supervision, regularization, curriculum learning, and GRPO.

## Install

Use Python 3.11 or 3.12. Clone the repository and create a fresh environment:

```bash
git clone https://github.com/dasheng-lab/BrickICL-Repro.git
cd BrickICL-Repro
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[model,plots]"
```

Linux is recommended. Native Windows pip installation requires [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with the **Desktop development with C++** workload to build PyBullet. Use `py -3.11 -m venv .venv` and `.venv\Scripts\Activate.ps1` for the environment steps. WSL2 can use the Linux commands above.

The package uses [BrickNet](https://github.com/kulits/BrickNet) for the assembly representation and geometry. Model inference and training require PyTorch; CUDA is recommended. For just the assembly example and scoring, `python -m pip install -e .` is sufficient.

The model extra selects the tested PyTorch 2.6, Transformers 4.51 and PEFT 0.15 series. The default Linux PyTorch wheel uses CUDA 12.4; choose the matching PyTorch 2.6 build for your driver or CPU before installing the project. Package/model downloads require access to PyPI and Hugging Face; configure your package index, HTTPS proxy, or a compatible Hub mirror through `HF_ENDPOINT` when your network requires one.

For a CPU-only environment, install the CPU wheel before the project command:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[model,plots]"
```

## Quick Start

Create a small task with two repeated towers and export its input and reference models:

```bash
python -m brickicl demo
```

This writes `runs/demo/input.jsonl`, `prefix.ldr` and `reference.ldr`. Open the LDraw models in a viewer such as [LDView](https://tcobbs.github.io/ldview/).

Run the released BrickNet PT baseline, score four continuations, and export the generated models:

```bash
python -m brickicl demo --generate
```

The base model and released adapter are loaded from Hugging Face on first use. The example is constructed in code and requires no dataset application. Predictions, metrics and viewable models are written under `runs/demo/`.

Score the demo predictions explicitly and draw the completion metrics:

```bash
python -m brickicl evaluate --predictions runs/demo/predictions.jsonl --output runs/demo/scores.json
python -m brickicl plot --scores runs/demo/scores.json --output runs/demo/figures
```

The plots are saved as `completion_scores.png` and `completion_scores.pdf`. These commands use only files created by the demo.

## Generation

Sample from the baseline or provide a base model and ordered adapters:

```bash
python -m brickicl generate --recipe bricknet_pt \
    --input runs/demo/input.jsonl --output runs/completion.jsonl

python -m brickicl generate --model Qwen/Qwen3-0.6B \
    --adapter kulits/BrickNet-0.6B-PT --adapter /path/to/trained-adapter \
    --input runs/demo/input.jsonl --output runs/completion.jsonl
```

[`configs/models.json`](configs/models.json) defines the paper model recipes, adapter merge order and checksums. Set `BRICKICL_WEIGHTS_ROOT` to use a local model directory; `python -m brickicl weights --list` lists the recipes. See [model setup](docs/MODELS.md).

## Evaluation

```bash
python -m brickicl evaluate --predictions runs/completion.jsonl --output runs/scores.json
python -m brickicl export runs/completion.jsonl --output runs/models
```

Pose F1 matches part type and symmetry-aware pose while ignoring color. Success@4 requires the first *n* new target bricks to match in part, color and pose in at least one of four samples. The supplied target brick is excluded, and later output is ignored. See [evaluation and paper figures](eval/README.md) for paired log-odds, independent generation and plotting commands.

## Training

Training configurations and study settings are in [`configs/`](configs/). The [training guide](docs/TRAINING.md) covers data preparation, Full-G/M-only training, Plain/SLA ordering, parameter sweeps and GRPO.

```bash
python scripts/train.py --config configs/training/bricknet-full-g.json
python scripts/sweep.py regularization --family qwen
```

## Data

Apply for the training and validation data through the **[Google request form provided by the BrickNet authors](https://forms.gle/dm4eYSa5gh4DqzRT6)**. Follow the [official data guide](https://github.com/kulits/BrickNet/blob/master/DATA.md) and our [data preparation instructions](DATA.md).

Collision evaluation uses BrickNet's convex part meshes:

```bash
python -m bricknet fetch-meshes
```

Set `BRICKNET_DATA` to use a custom directory. Datasets, checkpoints and generated outputs are stored separately from the source repository.

## Code

| Directory | Purpose |
| --- | --- |
| `src/brickicl/` | Assembly sampling, models, training utilities and scoring |
| `scripts/` | Data preparation, training, parameter sweeps and plotting commands |
| `configs/` | Model recipes and experiment settings |
| `eval/` | Benchmark construction, evaluation and paper figure builders |

## Acknowledgments

Built on [BrickNet](https://github.com/kulits/BrickNet) and [Qwen3](https://github.com/QwenLM/Qwen3). Please follow the upstream data and model licenses and cite BrickNet when using its representation, dataset or released models.

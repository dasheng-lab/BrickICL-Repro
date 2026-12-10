# BrickICL

Code for reference-guided LEGO assembly and independent generation with Qwen3-0.6B and BrickNet. The experiments cover Reference–Match–Answer (RMA) supervision, assembly ordering, regularization, learning-rate and curriculum studies, and GRPO with pose and physical-validity rewards.

## Data access

**Apply for the dataset through the [Google request form provided by the BrickNet authors](https://forms.gle/dm4eYSa5gh4DqzRT6).** Follow the [official BrickNet data instructions](https://github.com/kulits/BrickNet/blob/master/DATA.md) for the pretraining, supervised fine-tuning and validation splits, part metadata, and convex collision meshes.

Set `BRICKNET_DATA` to your local data directory, containing `dataset/` and `cvx/`. Data is managed separately from this code repository.

```bash
export BRICKNET_DATA=/path/to/bricknet-data
```

## Environment

Use Python 3.11 or 3.12. Install [BrickNet](https://github.com/kulits/BrickNet) in the same environment, then install this project:

```bash
git clone https://github.com/kulits/BrickNet.git ../BrickNet
python -m pip install -e ../BrickNet
python -m pip install -e . -r requirements.txt
export PYTHONPATH="$PWD/src:$(realpath ../BrickNet/src)${PYTHONPATH:+:$PYTHONPATH}"
```

Training and sampling require a compatible CUDA/PyTorch installation. The separate GRPO environment can be set up with `bash scripts/train/grpo/runner/install_vllm_env.sh`; its vLLM dependencies are pinned in that script. Plotting aggregate results requires NumPy and Matplotlib and runs on CPU.

## Directory layout

| Directory | Contents |
| --- | --- |
| `src/brickicl/` | Sampling, RMA preparation/training, matching, evaluation and viewer code |
| `scripts/train/rma/` | Corpus preparation and structural assembly construction |
| `scripts/train/assembly_order/` | Plain/SLA data preparation, training and shared pose metrics |
| `scripts/train/qwen/` | Qwen baseline, ordering and regularization training |
| `scripts/train/grpo/` | Active GRPO runner and pose/validity rewards |
| `eval/` | Dataset construction, completion/independent scoring and paper plotting |
| `RL/`, `nzd-supertry/` | Original experiment workflows, retaining their subdirectories |
| `reproduce/`, `repro/` | Experiment drivers, parameter studies, rendering and analysis source |
| `models/`, `runs/` | Local model files and experiment outputs |

Datasets, model tensors, prediction files, result tables and generated figures are excluded from Git tracking.

## Local weights

[`WEIGHTS.json`](WEIGHTS.json) records the original relative paths, file sizes, SHA-256 checksums and **ordered adapter dependencies** for the paper models and GRPO ablations. For example, a BrickNet GRPO model merges Qwen3-0.6B, the official PT adapter, the SLA adapter and then the GRPO adapter, in that order.

Point `BRICKICL_WEIGHTS_ROOT` to a directory containing these paths. The prepared cluster checkout is `/2023533011/limzh/shensx/BrickICL-Repro-submit-20261209`; its weight paths follow the original project layout.

```bash
export BRICKICL_WEIGHTS_ROOT=/path/to/weight-root
python scripts/check_weights.py --list
python scripts/check_weights.py --recipe grpo_pt --hash
# Check all paper and ablation adapters:
python scripts/check_weights.py --hash
```

The registry contains path and model metadata; model tensors are stored separately on the cluster.

## Training

Source `scripts/env.sh` to configure `BRICKNET_DATA`, `RUNS` and `LOGS`, or set them explicitly. Entry points expose their training and input arguments through `--help`.

| Experiment | Entry point |
| --- | --- |
| RMA construction | `scripts/train/rma/structural/build_structures.py`, `prepare_training.py` |
| BrickNet Full-G / M-only | `src/brickicl/posttrain/train_fullg06.py`, `train_bricknet06.py` |
| Plain / SLA | `scripts/train/assembly_order/training/train.py` |
| Qwen initialization | `scripts/train/qwen/baseline/train.py` |
| Qwen ordering | `scripts/train/qwen/assembly_order/train.py` |
| Regularization grid | `reproduce/run_rma_grid.py` |
| Learning rate / curriculum | `reproduce/run_lr_curriculum_study.py` |
| GRPO | `scripts/train/grpo/runner/run_grpo.sh` |

GRPO uses pose F-beta plus `GRPO_VALIDITY_WEIGHT` times the fraction of attempted new bricks that parse and avoid collisions. The main setting uses beta=2 and validity weight 0.5. Set `GRPO_VALIDITY_WEIGHT` to 0, 0.25, 0.5 or 1 for the validity ablation; the Python runner also accepts `--beta` and `--first-part`.

```bash
export SRC="$PWD"
export BRICKNET_REPO="$(realpath ../BrickNet)"
START="$BRICKICL_WEIGHTS_ROOT/models/BrickNet-0.6B-PT /path/to/sla/checkpoint" \
POOL=/path/to/sft_train DEV=/path/to/dev.jsonl GRPO_VALIDITY_WEIGHT=0.5 \
  bash scripts/train/grpo/runner/run_grpo.sh
```

## Sampling and scoring

Completion inputs are JSONL records containing `id`, `source_key`, `condition`, `prefix` and `target`. Paired reference examples may additionally contain `target_long` for conditional log-odds. Both `original` and `stretched` conditions share a `source_key`.

```bash
python scripts/generate.py --recipe grpo_pt \
  --input /path/to/completion_inputs.jsonl --samples 4 \
  --output runs/predictions/completion.jsonl
python eval/score.py --predictions runs/predictions/completion.jsonl \
  --output runs/scores/completion.json
```

Pose F1 matches part type and symmetry-aware pose, ignoring color. Success@4 requires a one-to-one match in part, color and pose among the first *n* new target bricks, with at least one successful draw out of four. Output after these *n* bricks is ignored. Decoding seeds are scored separately before averaging. The supplied target brick is part of the prefix and is excluded from the scored completion.

For independent generation, supply one starting brick per prefix. `--no-eos` suppresses EOS; the scorer caps the assembly at 100 total bricks and reports at most 99 new valid or collision-free bricks.

```bash
python scripts/generate.py --recipe frozen_official \
  --input /path/to/starting_bricks.jsonl --no-eos --max-new-tokens 6400 \
  --output runs/predictions/independent.jsonl
python eval/score_independent.py --predictions runs/predictions/independent.jsonl \
  --output runs/scores/independent.json
```

## Paper figures and tables

Run the plotting code against your local aggregate result directory. `all_results.json` contains one record per model and test order, using the fields `arm`, `order`, `delta_log_odds`, `pose_f1`, `success_at_4_percent`, and `generation`. Optional confidence intervals and local training logs add uncertainty bands and loss curves. Model labels and hyperparameter settings are in `eval/paper/display_metadata.json`.

```bash
python scripts/plot_paper.py \
  --results-root /path/to/local/evaluation \
  --project-root "$BRICKICL_WEIGHTS_ROOT" \
  --output runs/paper_plots
```

The command writes regularization heatmaps, learning-rate/curriculum panels, the ICL–IWL tradeoff figure and LaTeX table snippets. Pass `--length-stats /path/to/length_statistics.json` for length distributions and `--grpo-summary /path/to/current-dev-results.json` for GRPO ablation curves. Outputs are written to `runs/paper_plots/fig/` and `runs/paper_plots/tables/`; `paper_tables_figures.tex` assembles them into a document.

## Acknowledgments

This project uses [BrickNet](https://github.com/kulits/BrickNet), its assembly representation and collision tools, the released BrickNet PT adapter, and [Qwen3](https://github.com/QwenLM/Qwen3). Obtain upstream data and model files according to their authors' access instructions and licenses.

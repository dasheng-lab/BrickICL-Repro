# Evaluation and paper figures

## Completion

```bash
python -m brickicl generate --recipe bricknet_grpo \
    --input data/benchmark/p1_inputs.jsonl --samples 4 --max-new-tokens 2048 \
    --output runs/completion.jsonl
python -m brickicl evaluate --predictions runs/completion.jsonl --output runs/completion_scores.json
```

Each row contains four draws for one work, condition and decoding seed. Pose F1 uses part identity and symmetry-aware pose, ignoring color; Success@4 also requires color. Both score the first *n* new target bricks. The supplied first target brick belongs to the prefix and is excluded. Output after those *n* bricks does not affect success. Repeats are averaged within works before averaging works; three seeds remain three four-draw trials.

For paired original/stretched conditions, `target_long` enables teacher-forced log-odds including EOS. The scorer reports the paired difference between conditions, using the same source keys.

## Independent generation

Supply JSONL records with `id` and a `prefix` containing one starting brick:

```bash
python -m brickicl generate --recipe bricknet_pt \
    --input /path/to/starting_bricks.jsonl --samples 1 --no-eos --max-new-tokens 6400 \
    --output runs/independent.jsonl
python -m brickicl independent --predictions runs/independent.jsonl --output runs/independent_scores.json
```

The scorer caps the assembly at 100 total bricks, excludes the starting brick, and reports valid and collision-free prefix lengths of up to 99 new bricks. A missing convex collider produces a null collision score; coverage is reported separately. Omit `--no-eos` to evaluate natural stopping.

## Paper evaluation

Use the shared 100-work paired benchmark, its frontier-order version, and 64 single-brick starting prefixes:

```bash
python scripts/evaluate_paper.py \
    --inputs data/benchmark/p1_inputs.jsonl \
    --frontier data/benchmark/frontier/p1_inputs.jsonl \
    --starters /path/to/starting_bricks.jsonl \
    --output runs/evaluation
```

The recipe list and model mapping are in `configs/paper.json`. The command runs three decoding seeds, four draws per completion condition, and one continuation per starter per seed for each EOS mode. It writes raw predictions, scores, source-level bootstrap intervals and `all_results.json`. Use `--recipes bricknet_pt` to evaluate only the released baseline, or select other configured paper recipes with local adapters.

## Figures and tables

For a first run, plot the scores created by the demo without any paper result files:

```bash
python -m brickicl plot --scores runs/demo/scores.json --output runs/demo/figures
```

For the full paper figures and tables, first run the complete paper evaluation above:

```bash
python scripts/plot_paper.py --results-root runs/evaluation --output runs/paper_plots
```

The full paper plot builder consumes the complete model/order aggregate. It writes regularization heatmaps, learning-rate and curriculum panels, the ICL–IWL tradeoff, optional loss curves and LaTeX tables. Optional `--length-stats` and `--grpo-summary` inputs add length distributions and GRPO ablation curves.

You can also plot local aggregate files directly, using the same `--results-root` interface. No dataset examples or output artifacts are stored in this repository.

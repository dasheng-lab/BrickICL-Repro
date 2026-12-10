# Data preparation

Request the dataset using the [BrickNet authors' Google form](https://forms.gle/dm4eYSa5gh4DqzRT6). The [official data guide](https://github.com/kulits/BrickNet/blob/master/DATA.md) describes the graph batches, captions and path datasets.

Store the authorized files locally:

```text
bricknet-data/
  dataset/
    pt.npz.xz
    sft.npz.xz
    val.npz.xz
    captions_val.jsonl.xz
  cvx/
```

```bash
export BRICKNET_DATA=/path/to/bricknet-data
python -m bricknet fetch-meshes
```

The small task created by `python -m brickicl demo` uses hand-authored assemblies and works independently of these dataset files.

## Repeated-module augmentation

RMA constructs matching subassemblies with controlled edits and creates paired M-only/Full-G token caches. The caption mapping is a local JSON object from SFT source IDs to screened descriptions; it is used for the caption-conditioned controls.

```bash
python scripts/prepare_data.py rma \
    --captions /path/to/captions.json --output data/rma
```

The command builds geometry-disjoint splits, materializes the paired caches, and writes the shared training schedule and development selection. The training configuration templates use `data/rma/` by default.

## Assembly ordering

```bash
python scripts/prepare_data.py order --output data/order
```

This constructs Plain and SLA views from the same assemblies, using disjoint training and development source pools.

## Completion benchmark

```bash
python eval/benchmark/build.py --out data/benchmark
python eval/benchmark/validate.py --data data/benchmark
python eval/benchmark/frontier.py \
    --input data/benchmark/p1_inputs.jsonl --output data/benchmark/frontier
```

The benchmark builder constructs paired original/stretched reference conditions from validation graphs. Review the accepted assemblies and the source manifest before running evaluation. Each example supplies the first target brick in the prefix.

Completion JSONL records contain `id`, `source_key`, `condition`, `prefix` and `target`; paired benchmarks may instead contain `target_short`, `target_long` and `expected`. Keep `n_prefix` when a prompt ends at a partial action boundary. Independent generation uses one starting brick per prefix.

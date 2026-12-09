#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/activate.sh"
workspace="${DFS70K_WORKSPACE:-$BRICKICL_PROJECT/runs/restored_dfs70k_20261202}"
workers=${DFS70K_WORKERS:-8}
archive="$BRICKICL_RECOVERY/historical/previous/outputs"
source_tar="$BRICKICL_RECOVERY/dfs70k-original-sources.tgz"
early="$archive/DFS-posttrain-20261114"
final_archive="$archive/DFS-70k-20261114"
pt_cache="$BRICKICL_PROJECT/runs/restored_paper_rma_20261201/runs/posttrain_icl_v2/pt.cache.npz"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
umask 077
test -s "$source_tar"
test -s "$pt_cache"
mkdir -p "$workspace"
cd "$workspace"
exec 9>build.lock
flock -n 9
base=runs/dfs_posttrain_20261114
final=runs/dfs_70k_20261114
mkdir -p "$base" "$final" runs/posttrain_icl_v2 baseline/bricknet data
test -e "$base/sources.tgz" || ln -s "$source_tar" "$base/sources.tgz"
if [[ ! -e brickicl/posttrain/build_dataset.py ]]; then
    tar -xzf "$source_tar"
    touch brickicl/__init__.py
fi
test -e baseline/bricknet/data || ln -s "$BRICKNET_DATA" baseline/bricknet/data
test -e data/bricknet || ln -s "$BRICKNET_DATA" data/bricknet
test -e runs/posttrain_icl_v2/pt.cache.npz || ln -s "$pt_cache" runs/posttrain_icl_v2/pt.cache.npz
for name in dfs_sampling.py build_v2_dfs.py build_v3_dfs.py prepare_corpus.py prepare_training.py data.py train.py bricknet_runtime.py; do
    cp "$early/$name" "$base/$name"
done
cp "$BRICKICL_REPRO/scripts/train/rma/preparation/curate_active.py" "$base/curate_active.py"
cp "$early/official_path_audit.json" "$base/official_path_audit.json"
"$BRICKICL_PYTHON" - "$base" <<'PY'
import json
import sys
from pathlib import Path

base = Path(sys.argv[1])
combined = json.loads((base / "official_path_audit.json").read_text())
for split in ("pt", "sft"):
    audit = combined[split]
    if sum(audit["length_histogram"].values()) != audit["rows"]:
        raise ValueError(f"Incomplete archived length audit for {split}")
    (base / f"official_{split}_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
PY
for name in caption_rules.py build_v3_extra.py build_extra.py assemble_70k.py prepare_70k_training.py data.py train.py bricknet_runtime.py; do
    cp "$final_archive/$name" "$final/$name"
done
export PYTHONPATH="$PWD/$final:$PWD/$base:$PWD"
"$BRICKICL_PYTHON" -c 'from bricknet import load_catalog; import build_v2_dfs, build_v3_dfs, prepare_corpus, curate_active, build_extra, assemble_70k; print("DFS-70k imports ready; catalog:", len(load_catalog().id_to_stem))'
if [[ ${1:-} == --check ]]; then exit 0; fi

if [[ ! -s "$base/raw_v2/metadata.json" ]]; then
    "$BRICKICL_PYTHON" -u "$base/build_v2_dfs.py" --out "$base/raw_v2" --walks 8 --workers "$workers" --include-pt
fi
if [[ ! -s "$base/raw_v3/metadata.json" ]]; then
    "$BRICKICL_PYTHON" -u "$base/build_v3_dfs.py" --out "$base/raw_v3" --pt-cache runs/posttrain_icl_v2/pt.cache.npz --walks 6 --workers "$workers"
fi
if [[ ! -s "$base/corpus/READY.json" || ! -s "$base/cache/PT_G/READY.json" ||
      ! -s "$base/cache/PT_M/READY.json" || ! -s "$base/cache/SFT_G/READY.json" ||
      ! -s "$base/cache/SFT_M/READY.json" ]]; then
    "$BRICKICL_PYTHON" -u "$base/prepare_corpus.py"
fi
"$BRICKICL_PYTHON" -u "$base/prepare_training.py"
"$BRICKICL_PYTHON" -u "$base/curate_active.py"
"$BRICKICL_PYTHON" -u "$final/build_extra.py"
"$BRICKICL_PYTHON" -u "$final/assemble_70k.py"
"$BRICKICL_PYTHON" -u "$final/prepare_70k_training.py"
"$BRICKICL_PYTHON" - "$final_archive" "$final" <<'PY'
import json
import sys
from pathlib import Path

archived, restored = map(Path, sys.argv[1:])
names = ["DATA_READY.json", "TRAINING_READY.json", "EXTRA_READY.json"]
matches = {name: json.loads((archived / name).read_text()) == json.loads((restored / name).read_text())
           for name in names}
result = {"state": "verified" if all(matches.values()) else "different_from_archive",
          "archived_reports_match": matches}
(restored / "RECOVERY_VERIFIED.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
if not all(matches.values()):
    raise SystemExit("DFS-70k rebuilt; compare the archived census before using it as the original split")
PY

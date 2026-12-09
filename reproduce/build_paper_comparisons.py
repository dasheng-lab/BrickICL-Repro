"""Pack the verified, paired test generations into case-sized Viewer bundles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import re

from bricknet import decode_graph, graph_to_ldr, parse_sample, tree_to_graph
from brickicl.eval.match import same_pose
import numpy as np
from scipy.optimize import linear_sum_assignment


MODELS = (
    ("frozen_official", "BrickNet PT"),
    ("post_pt", "BrickNet RMA M-only"),
    ("fullg_pt", "BrickNet RMA Full-G"),
    ("direct_m", "Qwen3 RMA M-only"),
    ("direct_g", "Qwen3 RMA Full-G"),
    ("qwen_regularized_1500", "Qwen3 Full-G · 0.05 / 0.10"),
    ("qwen_regularized_1000", "Qwen3 Full-G · 0.10 / 0.15"),
    ("plain", "BrickNet Plain"),
    ("masked", "BrickNet SLA"),
    ("grpo_pt", "BrickNet SLA + GRPO"),
    ("qwen_order_plain", "Qwen3 Plain"),
    ("qwen_order_masked", "Qwen3 SLA"),
    ("qwen_official", "Qwen3 官方路径对照"),
    ("frozen_sft", "BrickNet 官方 SFT"),
    ("post_sft", "BrickNet SFT · RMA M-only"),
    ("fullg_sft", "BrickNet SFT · RMA Full-G"),
)

PACKER = None
PARTS = None


def initialize(project):
    global PACKER, PARTS
    spec = importlib.util.spec_from_file_location("viewer_pack", project / "baseline/repro/viewer/pack.py")
    PACKER = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PACKER)
    PARTS = PACKER.build_index()


def read(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(row) for row in stream if row.strip()]


def placement(text):
    parsed = parse_sample(text)
    if not parsed.tree.parts:
        return [], []
    graph = tree_to_graph(parsed.tree)
    lines = [line for line in graph_to_ldr(graph).splitlines() if line.startswith("1 ")]
    parts = [(part.part_id, pose) for part, pose in zip(parsed.tree.parts, decode_graph(graph), strict=True)]
    assert len(lines) == len(parts)
    return lines, parts


def matched_indices(generated, reference, cut):
    """Return placement indices for a one-to-one Pose F1 match over the full suffix."""
    generated, reference = generated[cut:], reference[cut:]
    matches = np.zeros((len(generated), len(reference)), dtype=np.int8)
    for i, (part_id, pose) in enumerate(generated):
        for j, (target_id, target_pose) in enumerate(reference):
            if part_id == target_id and same_pose(part_id, pose, target_pose):
                matches[i, j] = 1
    rows, cols = linear_sum_assignment(-matches)
    return [int(row) + cut for row, col in zip(rows, cols) if matches[row, col]]


def number(case):
    return int(case["source_key"].split(":")[-1])


def pack_case(job):
    directory, case, results, audit = job
    prefix, _ = placement(case["prefix"])
    reference, target_parts = placement(case["prefix"] + case["target_" + case["expected"]])
    cut = len(prefix)
    assert len(prefix) == case["n_prefix"] and len(reference) > len(prefix), case["id"]
    cards = {"input": [{"lines": prefix, "parts": 0}], "target": [{"lines": reference, "parts": len(reference) - len(prefix)}]}
    required = set(prefix) | set(reference)
    for arm, result in results.items():
        assert result["prime"] == 1 and result["prefix_sha256"] == case["prefix_sha256"]
        samples = []
        for sample in result["samples"]:
            lines, parts = placement(case["prefix"] + sample["text"])
            required.update(lines)
            matched = matched_indices(parts, target_parts, cut)
            if "pose_f1_untruncated" in sample:
                expected_f1 = 2 * len(matched) / (max(0, len(parts) - cut) + len(target_parts) - cut)
                assert np.isclose(expected_f1, sample["pose_f1_untruncated"]), (case["id"], arm)
            samples.append({
                "lines": lines[cut:] if lines[:cut] == prefix else lines,
                "append": lines[:cut] == prefix,
                "f1": sample["pose_f1"], "exact": sample["exact"], "parseOk": sample["parse_ok"],
                "parts": max(0, len(lines) - cut), "matched": matched,
            })
        cards[arm] = samples
    library, missing = PACKER.embed(sorted(required), PARTS)
    assert not missing, (case["id"], missing)
    files = re.split(r"(?m)(?=^0 FILE )", library, maxsplit=2)
    assert len(files) == 3
    key = f"{number(case)}-{case['condition']}"
    path = directory / f"{key}.json.gz"
    payload = {"source": number(case), "condition": case["condition"], "prefix": len(prefix),
               "library": files[2], "cards": cards}
    if audit:
        evidence = audit["conditions"][case["condition"]]
        assert evidence["prefix"] == cut
        assert evidence["target"] == list(range(cut - case["prime"], len(reference)))
        payload["references"] = sorted({i for copy in evidence["references"] for i in copy})
        assert payload["references"] and max(payload["references"]) < cut - case["prime"]
        payload["targetStart"] = evidence["target"][0]
        payload["azimuth"] = audit.get("azimuth", 0)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(),
                                  compresslevel=5, mtime=0))
    tmp.replace(path)
    return str(number(case)), case["condition"], path.name


def build(project, output, workers, names_file, root, inputs_file, audit_file, example, study_file):
    output.mkdir(parents=True, exist_ok=True)
    names = json.loads(names_file.read_text(encoding="utf-8"))
    inputs_file = inputs_file or root / "frozen_official_dfs_64/p1_inputs.jsonl"
    test_digest = hashlib.sha256(inputs_file.read_bytes()).hexdigest()
    model_sources = {arm: (label, root / f"{arm}_dfs_64/results/{arm}") for arm, label in MODELS}
    presets = {}
    if study_file:
        for item in json.loads(study_file.read_text(encoding="utf-8")):
            arm, label = item["arm"], item["label"]
            if arm in model_sources:
                raise ValueError(f"Duplicate Viewer model: {arm}")
            model_sources[arm] = label, Path(item["result"])
            presets.setdefault(item["backbone"], []).append(arm)
    arms = {}
    for arm, (_, result) in model_sources.items():
        verified = json.loads((result / "VERIFIED.json").read_text(encoding="utf-8"))
        assert verified["input_sha256"] == test_digest, arm
        assert verified["completion_samples"] == 800, arm
        arms[arm] = {row["id"]: row for row in read(result / "p1.scored.jsonl")}
    inputs = read(inputs_file)
    input_ids = {row["id"] for row in inputs}
    assert set(names) == {str(number(row)) for row in inputs}
    assert all(re.fullmatch(r"[\u3400-\u9fffA-Z0-9]{2,12}", name) for name in names.values())
    for result in arms.values():
        assert len(result) == 200 and all(len(row["samples"]) == 4 for row in result.values())
        assert input_ids == set(result)
    destination = output / "dfs"
    destination.mkdir(exist_ok=True)
    audit = {}
    if audit_file:
        entries = json.loads(audit_file.read_text())
        assert len(entries) == 100 and all(not entry["defects"] for entry in entries)
        audit = {entry["source"]: entry for entry in entries}
    jobs = ((destination, case, {arm: scores[case["id"]] for arm, scores in arms.items()},
             audit[number(case)] if audit else None)
            for case in inputs)
    cases = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(project,)) as pool:
        for source, condition, name in pool.map(pack_case, jobs, chunksize=3):
            cases.setdefault(source, {})[condition] = f"dfs/{name}"
    assert len(cases) == 100 and all(set(paths) == {"original", "stretched"} for paths in cases.values())
    print("dfs", len(cases), len(arms), flush=True)
    metadata = {"layouts": {"dfs": {"cases": cases, "models": list(arms)}},
                "caseOrder": sorted(cases, key=lambda sid: (int(sid) != example, int(sid))),
                "models": {arm: label for arm, (label, _) in model_sources.items()},
                "default": [arm for arm, _ in MODELS[:10]], "presets": presets,
                "names": names, "example": example}
    temporary = output / "index.tmp"
    temporary.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    temporary.replace(output / "index.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--names", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--example", type=int, default=114)
    parser.add_argument("--study", type=Path, help="JSON model labels and verified result paths for a new study")
    args = parser.parse_args()
    build(args.project, args.output, args.workers, args.names,
          args.eval_root or args.project / "runs/restored_paper_eval", args.inputs, args.audit, args.example,
          args.study)


if __name__ == "__main__":
    main()

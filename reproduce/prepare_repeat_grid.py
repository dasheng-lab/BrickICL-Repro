"""Match the reviewed benchmark scores to the original 18 Full-G checkpoints."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reviewed_rows(root):
    reports = read_csv(root / "results/repeat-benchmark-results.csv")
    arms = (root / "retest/arms.txt").read_text().splitlines()
    if len(arms) != 32 or len(set(arms)) != 32 or [row["arm"] for row in reports] != arms:
        raise ValueError("Expected the same 32 unique arms in the run manifest and summary")
    source = digest(root / "approved/p1_inputs.jsonl")
    checkpoints = {}
    for row in reports:
        arm = row["arm"]
        directory = root / "retest" / f"{arm}_dfs_64/results" / arm
        verified = read_json(directory / "VERIFIED.json")
        metrics = read_json(directory / "metrics.json")
        model = metrics["model"]
        scores = {
            "pose_f1_original": metrics["completion"]["1"]["f1"]["original"],
            "pose_f1_stretched": metrics["completion"]["1"]["f1"]["stretched"],
        }
        paired = {}
        teacher = directory / "teacher_forced_dlo.csv"
        if digest(teacher) != verified["output_sha256"][teacher.name]:
            raise ValueError(f"Teacher-forced scores changed for {arm}")
        for item in read_csv(teacher):
            paired.setdefault(item["source"], {})[item["condition"]] = float(item["log_odds"])
        if len(paired) != 100 or any(set(case) != {"original", "stretched"} for case in paired.values()):
            raise ValueError(f"Invalid paired scores for {arm}")
        scores["delta_log_odds"] = math.fsum(
            case["stretched"] - case["original"] for case in paired.values()
        ) / len(paired)
        if (verified["input_sha256"] != source or verified["sources"] != 100
                or verified["completion_samples"] != 800 or row["paired_works"] != "100"
                or row["samples_per_condition"] != "400"
                or any(not math.isclose(float(row[key]), value) for key, value in scores.items())):
            raise ValueError(f"Summary does not match verified evaluation {arm}")
        adapters = tuple(Path(path).resolve(strict=True) for path in model["adapters"])
        if not adapters or adapters in checkpoints:
            raise ValueError(f"Missing or ambiguous checkpoint chain for {arm}")
        checkpoints[adapters] = row, verified["weights_sha256"]
    return reports, checkpoints


def merge_grid(project, legacy, checkpoints):
    expected = {(model, wd, drop) for model in ("Qwen", "BrickNet")
                for wd in (.01, .05, .10) for drop in (.05, .10, .15)}
    rows = []
    for row in read_csv(legacy):
        model = row["model"]
        key = model, float(row["weight_decay"]), float(row["dropout"])
        if key not in expected or row["is_probe"].lower() != "false" or int(row["n"]) != 256:
            raise ValueError(f"Unexpected or incomplete original grid configuration {key}")
        expected.remove(key)
        checkpoint = Path(row["checkpoint"]).resolve(strict=True)
        adapters = (checkpoint,)
        if model == "BrickNet":
            adapters = ((project / "models/BrickNet-0.6B-PT").resolve(strict=True), checkpoint)
        if adapters not in checkpoints:
            raise ValueError(f"No reviewed result for {key} at {checkpoint}")
        report, fingerprints = checkpoints[adapters]
        actual = {Path(path).resolve(): value for path, value in fingerprints.items()}
        if set(actual) != set(adapters) or any(
                digest(path / "adapter_model.safetensors") != actual[path] for path in adapters):
            raise ValueError(f"Adapter weights changed for {key}")
        if report["checkpoint"] != str(int(checkpoint.name.rsplit("-", 1)[-1])):
            raise ValueError(f"Different checkpoint step for {key}")
        rows.append({
            **{k: row[k] for k in ("model", "weight_decay", "dropout", "checkpoint", "n", "is_probe",
                                  "no_eos_valid", "no_eos_lower95", "no_eos_upper95")},
            "arm": report["arm"],
            "repeat100_delta_log_odds": report["delta_log_odds"],
            "pose_f1_original": report["pose_f1_original"],
            "pose_f1_stretched": report["pose_f1_stretched"],
        })
    if expected:
        raise ValueError(f"Missing original grid configurations {sorted(expected)}")
    return rows


def write_markdown(path, reports, grid):
    lengths = {row["arm"]: float(row["no_eos_valid"]) for row in grid}
    lines = [
        "### 新版重复子装配测试集（32 个权重）",
        "",
        "100 件作品各有正常版与加长版。补全给第一块，每件每条件采样 4 次。"
        "Δ log-odds 使用加长答案完整序列的概率（含 EOS）。",
        "",
        "禁 EOS 有效长度沿用原 3×3 网格，每格 256 次独立生成。表中为相同 checkpoint 的平均有效积木数。",
        "",
        "| 模型 | 步数 | Δ log-odds | 正常 Pose F1 | 加长 Pose F1 | 禁 EOS 有效长度（原网格） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in reports:
        length = f"{lengths[row['arm']]:.2f}" if row["arm"] in lengths else "—"
        lines.append(f"| {row['model']} | {row['checkpoint']} | {float(row['delta_log_odds']):+.3f} | "
                     f"{float(row['pose_f1_original']):.4f} | {float(row['pose_f1_stretched']):.4f} | {length} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("reviewed_run", type=Path)
    parser.add_argument("legacy_grid", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reports, checkpoints = reviewed_rows(args.reviewed_run)
    grid = merge_grid(args.project, args.legacy_grid, checkpoints)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "fullg_repeat_grid.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(grid[0]))
        writer.writeheader()
        writer.writerows(grid)
    write_markdown(args.output / "repeat-evaluation.md", reports, grid)
    print(f"Verified {len(reports)} weights and matched {len(grid)} original grid checkpoints")


if __name__ == "__main__":
    main()

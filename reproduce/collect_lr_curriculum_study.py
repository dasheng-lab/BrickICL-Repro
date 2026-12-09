"""Summarize verified learning-rate and curriculum weights on the reviewed DFS test set."""
import argparse
import csv
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def log_odds(path):
    paired = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            scores = paired.setdefault(row["source"], {})
            condition = row["condition"]
            if condition in scores:
                raise ValueError(f"Duplicate {row['source']} {condition}")
            scores[condition] = float(row["log_odds"])
    assert len(paired) == 100 and all(set(s) == {"original", "stretched"} for s in paired.values())
    return math.fsum(s["stretched"] - s["original"] for s in paired.values()) / len(paired)


def collect(root, plan, partial):
    results = []
    for job in plan["arms"]:
        arm = job["name"]
        destination = root / f"evaluation/{arm}_dfs_{plan['independent_samples_per_no_eos']}/results" / arm
        marker = destination / "VERIFIED.json"
        scores = destination / "teacher_forced_dlo.csv"
        if not (marker.is_file() and scores.is_file()):
            if partial:
                continue
            raise FileNotFoundError(f"{arm} has pending evaluation")
        verified = read(marker)
        metrics = read(destination / "metrics.json")
        config = job["training"]
        assert verified["input_sha256"] == plan["test_digest"]
        assert verified["completion_samples"] == 800
        assert metrics["no_eos"]["samples"] == plan["independent_samples_per_no_eos"]
        assert metrics["no_eos"]["eos_suppression_verified"]
        assert metrics["physical"]["samples"] == 64
        checkpoint = Path(metrics["model"]["adapters"][-1])
        step = int(checkpoint.name.rsplit("-", 1)[1])
        assert step == plan["step_budget"] and (checkpoint / "adapter_model.safetensors").is_file()
        dev = read(checkpoint / "provenance.json")["dev"]
        f1 = metrics["completion"]["1"]["f1"]
        results.append({
            "arm": arm, "backbone": job["family"], "step": step,
            "learning_rate": config["lr"], "weight_decay": config["weight_decay"],
            "lora_dropout": config["lora"]["dropout"], "full_g_share": job["weight_g"],
            "supervision": job.get("regime", "full_g" if job["weight_g"] else "m_only"),
            "dev_full_g_loss": dev["G"], "dev_m_only_loss": dev["M"],
            "delta_log_odds": log_odds(scores),
            "pose_f1_original": f1["original"], "pose_f1_stretched": f1["stretched"],
            "natural_valid_length": metrics["physical"]["valid_length"],
            "no_eos_valid_length": metrics["no_eos"]["valid_length"], "no_eos_samples": metrics["no_eos"]["samples"],
            "checkpoint": str(checkpoint),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    root = args.root
    plan = read(root / "study-plan.json")
    rows = collect(root, plan, args.partial)
    if not rows:
        print("No verified result yet")
        return
    out = root / ("partial" if args.partial else "results")
    out.mkdir(exist_ok=True)
    temporary = out / "study-results.csv.tmp"
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(out / "study-results.csv")
    lines = [
        "# 学习率与混合监督实验",
        "",
        "两种骨干均比较 500 步的匹配 checkpoint。混合监督和分阶段训练各使用 75% Full-G 和 25% M-only。",
        "补全使用新版 100 对 DFS 作品，每件每条件生成 4 次。独立生成有效长度按每权重 256 次禁 EOS 采样计算。",
        "",
        "| 模型 / 实验 | 学习率 | Δ log-odds | 正常 Pose F1 | 加长 Pose F1 | 禁 EOS 有效长度 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['arm']} | {row['learning_rate']:.2g} | {row['delta_log_odds']:+.3f} | "
            f"{row['pose_f1_original']:.4f} | {row['pose_f1_stretched']:.4f} | "
            f"{row['no_eos_valid_length']:.2f} |"
        )
    (out / "study-results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Verified {len(rows)}/{len(plan['arms'])} matched checkpoints")


if __name__ == "__main__":
    main()

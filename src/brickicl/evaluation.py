"""Score first-n Pose F1, Success@4 and paired reference log-odds."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean

from brickicl.eval.completion import score_completion
from brickicl.jsonl import read_jsonl


def log_odds(logp):
    if not math.isfinite(logp) or logp >= 0:
        raise ValueError("Expected a finite negative log probability")
    return logp - math.log(-math.expm1(logp))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        rows = read_jsonl(args.predictions)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    scored, paired = [], defaultdict(dict)
    for row in rows:
        samples = row.get("samples")
        if not isinstance(samples, list) or len(samples) != 4:
            parser.error("Success@4 requires exactly four samples per row and decoding seed")
        target = row.get("target")
        if target is None:
            target = row.get("target_" + row.get("expected", ""))
        if not isinstance(target, str):
            parser.error(f"Target missing for {row.get('id')}")
        source = row.get("source_key", row["id"])
        seed = row.get("seed", 0)
        sample_scores = [score_completion(row["prefix"], target,
                         s["text"] if isinstance(s, dict) else s, row.get("n_prefix")) for s in samples]
        scored.append({"id": row["id"], "source_key": source, "seed": seed,
                       "condition": row.get("condition"), "samples": sample_scores,
                       "pose_f1": mean(s["pose_f1"] for s in sample_scores),
                       "success_at_4": any(s["success"] for s in sample_scores)})
        if row.get("condition") in ("original", "stretched") and "target_logp" in row:
            pair = paired[source, seed]
            condition = row["condition"]
            if condition in pair:
                parser.error(f"Duplicate source, seed and condition: {source}, {seed}, {condition}")
            pair[condition] = log_odds(row["target_logp"])

    def aggregate(group):
        # Average repeats within works, then average works. Each seed remains a
        # four-draw trial; repeats are never pooled into a twelve-draw trial.
        works = defaultdict(list)
        seen = set()
        for row in group:
            identity = row["source_key"], row["condition"], row["seed"]
            if identity in seen:
                raise ValueError(f"Duplicate prediction row: {identity}")
            seen.add(identity)
            works[identity[:2]].append(row)
        return {"works": len({identity[0] for identity in works}), "work_conditions": len(works),
                "pose_f1": mean(mean(r["pose_f1"] for r in repeated) for repeated in works.values()),
                "success_at_4_percent": 100 * mean(mean(r["success_at_4"] for r in repeated)
                                                   for repeated in works.values())}

    summary = {"metric_version": "first-n-part-color-pose-success4-v1", "rows": len(scored),
               "draws_per_seed": 4, **aggregate(scored)}
    summary["by_condition"] = {c: aggregate([r for r in scored if r["condition"] == c])
                               for c in sorted({r["condition"] for r in scored if r["condition"] is not None})}
    deltas = defaultdict(list)
    for (source, seed), values in paired.items():
        if set(values) == {"original", "stretched"}:
            deltas[source].append(values["stretched"] - values["original"])
    if deltas:
        summary.update(delta_log_odds=mean(map(mean, deltas.values())), paired_sources=len(deltas))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "rows": scored}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

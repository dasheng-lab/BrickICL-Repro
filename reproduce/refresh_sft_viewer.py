"""Add the restored first-brick and independent samples to existing Viewer groups."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from brickicl.viz.lazy_catalog import _write_json, write_catalog
from rebuild_viewer_catalog import Viewer, read, source_number
from collect_fresh_results import paper_row


ARMS = ("frozen_sft", "post_sft", "fullg_sft")
PROVENANCE = "new_inference_on_restored_checkpoint"
INFO_ANCHOR = "  $('infoContent').innerHTML = " + chr(96) + '<div class="title">' + chr(36) + "{esc(e.group"
SAMPLE_METRICS = '''  const evaluation = e.evaluation_metrics;
  if (Number.isFinite(evaluation?.pose_f1)) stats.push("Pose F1 " + evaluation.pose_f1.toFixed(3));
  if (typeof evaluation?.exact === "boolean") stats.push(evaluation.exact ? "完全匹配" : "部分匹配或未命中");
  if (Number.isFinite(evaluation?.valid_length)) stats.push("有效长度 " + evaluation.valid_length + " 块");
  if (Number.isFinite(evaluation?.collision_free_length)) stats.push("无碰撞长度 " + evaluation.collision_free_length + " 块");
'''


def add_arm(viewer, project, arm, historical):
    completion = [row for row in historical
                  if row.get("arm") == arm and row["file"].startswith("archived_completion/")]
    independent = [row for row in historical
                   if row.get("arm") == arm and row["file"].startswith("archived_free/")]
    assert len(completion) == 144 and len(independent) == 4
    context = project / "runs/restored_paper_eval" / f"{arm}_dfs_64"
    scored = context / "results" / arm
    paper_row(scored, "dfs", arm)
    inputs = {row["id"]: row for row in read(context / "p1_inputs.jsonl")}
    predictions = {row["id"]: row for row in read(scored / "p1.scored.jsonl")}
    seen = Counter()
    for old in completion:
        source, condition = old["source"], old["condition"]
        case_id = f"val:{source}:{condition}"
        case, answer = inputs[case_id], predictions[case_id]
        assert source == source_number(case) and case["prime"] == answer["prime"] == 1
        assert case["prefix_sha256"] == answer["prefix_sha256"]
        index = seen[case_id]
        seen[case_id] += 1
        sample = answer["samples"][index]
        label = "原始" if condition == "original" else "加长"
        viewer.add(old["file"].replace("archived_completion/", "replayed_completion/", 1),
                   case["prefix"] + sample["text"], old["task"], old["group"],
                   f"#{source} · {label} · 重评 {index + 1}/4", source=source, arm=arm,
                   condition=condition, sample_index=index, prime=1, heldout_from=case["n_prefix"],
                   collisions=sample["collisions"], caption=old["caption"],
                   evaluation_metrics={key: sample[key] for key in ("pose_f1", "node_f1", "parse_ok", "exact")},
                   provenance=PROVENANCE)
    assert len(seen) == 36 and set(seen.values()) == {4}
    for mode, filename, label in (
        ("natural", "free.scored.jsonl", "允许 EOS"),
        ("no_eos", "free_no_eos.scored.jsonl", "禁止 EOS"),
    ):
        samples = read(scored / filename)
        assert len(samples) == 64
        for index, sample in enumerate(samples[:4]):
            viewer.add(f"replayed_free/{arm}/{mode}_s{index + 1}.mpd", sample["text"],
                       independent[0]["task"], independent[0]["group"], f"{label} · 重评 {index + 1}/4",
                       arm=arm, from_scratch=True, heldout_from=0, sample_index=index, eos_condition=mode,
                       collisions=sample["collisions"],
                       evaluation_metrics={key: sample[key] for key in ("valid_length", "collision_free_length")},
                       provenance=PROVENANCE)


def refresh(project, target):
    models = target / "models"
    catalog = json.loads((models / "catalog.json").read_text(encoding="utf-8"))
    manifest = json.loads((models / "manifest.json").read_text(encoding="utf-8"))
    pages = {}
    for name in ("index.html", "paper.html"):
        page = target / name
        html = page.read_text(encoding="utf-8")
        if SAMPLE_METRICS not in html:
            assert html.count(INFO_ANCHOR) == 1, name
            pages[page] = html.replace(INFO_ANCHOR, SAMPLE_METRICS + INFO_ANCHOR)
    with TemporaryDirectory(prefix="sft_viewer_", dir=target.parent) as temporary:
        stage = Path(temporary)
        viewer = Viewer(project, stage, {})
        for arm in ARMS:
            add_arm(viewer, project, arm, manifest)

        replacements = {r["file"]: r for r in viewer.rows}
        assert len(replacements) == 456
        additions = defaultdict(list)
        for row in viewer.rows:
            additions[row["task"], row["group"]].append(row)
        present = set()
        combined = []
        for row in manifest:
            key = row["task"], row["group"]
            if key in additions and key not in present:
                combined.extend(additions[key])
                present.add(key)
            if row["file"] not in replacements:
                combined.append(row)
            if key in additions and row["file"] not in replacements:
                dest = stage / "models" / row["file"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(models / row["file"], dest)
        assert len(present) == 6 and len({r["file"] for r in combined}) == len(combined)
        updated = [row for row in combined if (row["task"], row["group"]) in additions]
        write_catalog(stage / "models", updated)
        refreshed = json.loads((stage / "models/catalog.json").read_text(encoding="utf-8"))
        groups = {group["id"]: group for group in refreshed["groups"]}
        assert set(groups) <= {group["id"] for group in catalog["groups"]}
        catalog["groups"] = [groups.get(group["id"], group) for group in catalog["groups"]]

        for row in viewer.rows:
            path = models / row["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            (stage / "models" / row["file"]).replace(path)
        for folder in ("meta", "groups"):
            for file in (stage / "models" / folder).glob("*.json"):
                file.replace(models / folder / file.name)
        _write_json(models / "manifest.json", combined)
        _write_json(models / "catalog.json", catalog)
        status = target / "RESTORATION.json"
        restored = json.loads(status.read_text(encoding="utf-8"))
        restored.update(groups=dict(Counter(group["task"] for group in catalog["groups"])),
                        entries=len(combined), hidden=len(catalog["hidden_entries"]))
        _write_json(status, restored)
        for page, html in pages.items():
            updated = page.with_suffix(".pending")
            updated.write_text(html, encoding="utf-8")
            updated.replace(page)
        print(f"{len(viewer.rows)} refreshed SFT samples across 6 groups; {len(combined)} listed samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("viewer", type=Path)
    args = parser.parse_args()
    refresh(args.project, args.viewer)


if __name__ == "__main__":
    main()

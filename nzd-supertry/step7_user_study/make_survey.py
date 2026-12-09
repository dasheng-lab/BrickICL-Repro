"""Build the questionnaire data from study.json and the shared test results (step 8).

Two kinds of question, both answered by ranking lettered candidates from best to worst:

  completion  one test row of step 8. The page shows the row's input G \\ M, the reference answer (G \\ M plus
              the true M), and the candidates: G \\ M plus what each model wrote.
  generation  one unconditional sample per model from step 9 (the samples that stop on their own): whole
              models built from nothing, no input and no reference. Sample i of every model forms question i.

The candidates are lettered in a random order that differs from question to question; which model is behind a
letter is not in anything the page loads.

Models that wrote exactly the same parts share one candidate (a ranking cannot order two identical pictures);
the rank it gets counts for each of them. A row where all models wrote the same thing has nothing to rank:
a random draw passes over it, a row asked for by id is refused.

`cases` of a set is either a list of ids, or {"random": N, "include": [ids]}: the listed ids plus rows drawn
at random (fixed seed) until the set has N questions.

Writes:
  site/data/survey.json     title, question text, candidate letters, the question ids with their candidate counts
  site/data/q/<id>.json     one question: caption, input lines, reference lines, the lettered candidates
  site/data/lib/, colors.ldr  the LDraw parts the questions need
  private/key.json          question id -> test row, and letter -> model(s); needed to analyse the answers,
                            never published

site/data derives from the gated dataset and becomes public when the site is published.

Usage (repo root, bricknet env):
  python nzd-supertry/step7_user_study/make_survey.py
"""

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE.parent / "step6_render_score"))
from common.assemble import _viewer_pack, case_id, ldr_lines, load_captions, load_eval  # noqa: E402


def generation_cases(results, spec, models, rng):
    """(case, {model: (LDraw lines, sample index)}) for the chosen sample indices of a generation set."""
    tag = spec.get("tag", "free")
    texts = {m: [json.loads(line)["text"] for line in open(results / f"{m}.{tag}.jsonl")] for m in models}
    n = min(map(len, texts.values()))
    cases = spec["cases"]
    if isinstance(cases, dict):
        fixed = [int(i) for i in cases.get("include", [])]
        rest = [i for i in range(n) if i not in fixed]
        rng.shuffle(rest)
        cases = sorted(fixed + rest[: max(0, cases["random"] - len(fixed))])
    for i in cases:
        if not 0 <= i < n:
            sys.exit(f"generation sample {i} does not exist (every model has {n})")
        yield str(i), {m: (ldr_lines(texts[m][i]), i) for m in models}


def part_file(line):
    """The part file an LDraw type-1 line refers to, spelled the way the part bundles are keyed."""
    return line.split(maxsplit=14)[14].strip().replace("\\", "/").lower()


def lib_name(part):
    return re.sub(r"[^\w.-]", "_", part) + ".json"


def pick_sample(result, how):
    if how == "first":
        return 0
    samples = result["samples"]
    return max(range(len(samples)), key=lambda i: (samples[i]["exact"], samples[i]["placed"], samples[i]["part_hits"], -i))


class PartLibrary:
    """Bundles an LDraw part with every sub-file it references, as the comparison viewer does."""

    def __init__(self):
        self.vp = _viewer_pack().viewer_pack()
        self.index = self.vp.build_index()

    def colors(self):
        path = REPO / "baseline/repro/viewer/colors.ldr"
        if not path.exists():
            self.vp.write_colors()
        return path

    def bundle(self, part):
        sections, queue, missing = {}, [part], []
        while queue:
            name = queue.pop()
            key = self.vp.loader_key(name)
            if key in sections:
                continue
            f = self.index.get(name.replace("\\", "/").lower())
            if f is None:
                missing.append(name)
                sections[key] = ""
                continue
            text = f.read_text(encoding="utf-8", errors="replace")
            sections[key] = text
            queue.extend(self.vp.sub_refs(text))
        return sections, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", type=Path, default=HERE / "study.json")
    ap.add_argument("--site", type=Path, default=HERE / "site")
    ap.add_argument("--key", type=Path, default=HERE / "private" / "key.json")
    args = ap.parse_args()

    study = json.loads(args.study.read_text())
    models = study["models"]
    letters = [chr(ord("A") + i) for i in range(len(models))]
    captions = load_captions()
    rng = random.Random(study.get("seed", 0))

    chosen = []                                   # (set name, kind, case, info, input lines, reference lines, {model: (lines, sample)})
    for name, spec in study["sets"].items():
        if spec.get("kind") == "generation":
            for case, added in generation_cases(REPO / spec["results"], spec, models, rng):
                info = {"val_model": None, "k": None, "n_prefix": 0, "jump": None, "caption": ""}
                chosen.append((name, "generation", case, info, [], [], added))
            continue
        test, runs = load_eval(REPO / spec["results"], models)
        by_case = {case_id(p): p for p in test}

        def build(case):
            """The question of one test row, or None when every model wrote the same parts."""
            row = test[by_case[case]]
            context = ldr_lines(row["prefix"])
            reference = ldr_lines(row["prefix"] + row["target"])
            assert reference[: len(context)] == context and len(reference) == row["n_prefix"] + row["k"], (name, case)
            added = {}
            for m in models:
                result = runs[m][by_case[case]]
                sample = pick_sample(result, study.get("sample", "first"))
                lines = ldr_lines(row["prefix"] + result["samples"][sample]["text"])
                assert lines[: len(context)] == context, (name, case, m)
                added[m] = (lines[len(context):], sample)     # empty when the completion adds no parsable part
            if len({tuple(sorted(lines)) for lines, _ in added.values()}) < 2:
                return None
            info = {"val_model": row["source"], "k": row["k"], "n_prefix": row["n_prefix"], "jump": row["jump"],
                    "caption": captions.get(row["source"], "")}
            return (name, "completion", case, info, context, reference[len(context):], added)

        cases = spec["cases"]
        fixed = cases.get("include", []) if isinstance(cases, dict) else cases
        missing = [c for c in fixed if c not in by_case]
        if missing:
            sys.exit(f"not in the {name} set: {missing}")
        picked = []
        for case in fixed:
            q = build(case)
            if q is None:
                sys.exit(f"{name}/{case}: every model wrote the same parts, nothing to rank; drop this case")
            picked.append(q)
        if isinstance(cases, dict):               # fill up with a random draw, passing over rows with nothing to rank
            pool = sorted((c for c in by_case if c not in fixed), key=lambda c: tuple(map(int, c.split("-"))))
            rng.shuffle(pool)
            passed = 0
            for case in pool:
                if len(picked) >= cases["random"]:
                    break
                q = build(case)
                if q is None:
                    passed += 1
                else:
                    picked.append(q)
            if passed:
                print(f"{name}: passed over {passed} drawn rows where every model wrote the same parts")
        chosen += picked

    rng.shuffle(chosen)                           # question ids carry no information about set or case
    width = max(2, len(str(len(chosen))))
    data = args.site / "data"
    for sub in ("q", "lib"):
        shutil.rmtree(data / sub, ignore_errors=True)
        (data / sub).mkdir(parents=True)
    library = PartLibrary()
    shutil.copyfile(library.colors(), data / "colors.ldr")

    questions, key, needed, digest = [], {}, set(), hashlib.sha1()
    for n, (name, kind, case, info, context, reference, added) in enumerate(chosen, 1):
        qid = f"Q{n:0{width}d}"
        same = {}                                 # models that wrote exactly the same parts share a candidate
        for m in models:
            same.setdefault(tuple(sorted(added[m][0])), []).append(m)
        groups = list(same.values())
        if len(groups) < 2:
            sys.exit(f"{name}/{case}: every model wrote the same parts, nothing to rank; drop this case")
        rng.shuffle(groups)                       # which candidate is A, B, ... in this question
        candidates = [{"label": letter, "added": added[g[0]][0]} for letter, g in zip(letters, groups)]
        parts = sorted({part_file(ln) for ln in context + reference + [ln for c in candidates for ln in c["added"]]})
        needed |= set(parts)
        q = {"id": qid, "kind": kind, "caption": info["caption"], "context": context, "reference": reference,
             "candidates": candidates, "parts": parts}
        text = json.dumps(q, ensure_ascii=False, separators=(",", ":"))
        (data / "q" / f"{qid}.json").write_text(text)
        digest.update(text.encode())
        questions.append({"id": qid, "kind": kind, "n": len(groups)})
        key[qid] = {"set": name, "kind": kind, "case": f"{name}/{case}", "val_model": info["val_model"], "k": info["k"],
                    "n_prefix": info["n_prefix"], "jump": info["jump"],
                    "candidates": dict(zip(letters, groups)),
                    "samples": {m: added[m][1] for m in models}, "n_added": {m: len(added[m][0]) for m in models}}

    absent = []
    for part in sorted(needed):
        sections, missing = library.bundle(part)
        absent += missing
        (data / "lib" / lib_name(part)).write_text(json.dumps(sections, separators=(",", ":")))
    if absent:
        print(f"{len(set(absent))} referenced files are not in the LDraw library: {sorted(set(absent))[:8]}")

    for field in ("title", "question"):
        digest.update(json.dumps(study[field], ensure_ascii=False, sort_keys=True).encode())
    version = f"brickicl-ranking-v1-{digest.hexdigest()[:12]}"
    seconds = study.get("seconds_per_question", 45)
    for kind in {q["kind"] for q in questions}:
        if kind not in study["question"]:
            sys.exit(f"study.json has {kind} questions but no question text for them")
    survey = {"schemaVersion": 2, "version": version, "title": study["title"], "question": study["question"],
              "letters": letters, "minutes": max(1, math.ceil(len(chosen) * seconds / 60)),
              "questions": questions}
    (data / "survey.json").write_text(json.dumps(survey, ensure_ascii=False, indent=1))
    args.key.parent.mkdir(parents=True, exist_ok=True)
    args.key.write_text(json.dumps({"version": version, "models": models, "questions": key}, indent=1))

    size = sum(f.stat().st_size for f in data.rglob("*") if f.is_file()) / 1e6
    per_set = {name: sum(1 for c in chosen if c[0] == name) for name in study["sets"]}
    empty = sum(1 for c in chosen for m in models if not c[6][m][0])
    shown = [q["n"] for q in questions]
    print(f"{len(chosen)} questions {per_set}, {len(models)} models, {sum(shown)} candidates shown "
          f"({len(models) * len(chosen) - sum(shown)} merged as identical), {len(needed)} part files, {size:.1f} MB -> {data}")
    print(f"candidates that add no part: {empty}")
    print(f"version {version}; key -> {args.key}")


if __name__ == "__main__":
    main()

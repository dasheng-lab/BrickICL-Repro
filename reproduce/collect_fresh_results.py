"""Collect results from completed evaluations using the original paper metrics."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean


ARMS = {
    'frozen_official': 'frozen_pt',
    'frozen_sft': 'frozen_sft',
    'post_pt': 'post_pt',
    'fullg_pt': 'fullg_pt',
    'post_sft': 'post_sft',
    'fullg_sft': 'fullg_sft',
    'plain': 'plain',
    'masked': 'masked',
    'direct_m': 'direct_m',
    'direct_g': 'direct_g',
    'qwen_order_plain': 'nzd_v2_plain',
    'qwen_order_masked': 'nzd_v2_masked',
    'qwen_regularized_1500': 'regularized_g',
    'qwen_regularized_1000': 'regularized_g_wd010_do015',
    'qwen_official': 'direct_bricknet',
    'grpo_pt': 'grpo_pt',
}
WD = (.01, .05, .10)
DROPOUT = (.05, .10, .15)


def load(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def mean_dlo(file):
    pairs = defaultdict(dict)
    with file.open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 200
    for r in rows:
        pairs[r['source']][r['condition']] = float(r['log_odds'])
    assert len(pairs) == 100 and all(set(v) == {'stretched', 'original'} for v in pairs.values())
    return mean(v['stretched'] - v['original'] for v in pairs.values())


def paper_row(path, layout, arm):
    proof = load(path / 'VERIFIED.json')
    assert proof['sources'] == 100 and proof['completion_samples'] == 800
    for name, expected in proof['output_sha256'].items():
        with (path / name).open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == expected, name
    cases = read_jsonl(path / 'p1.scored.jsonl')
    result = {'model': arm, 'order': layout, 'delta_log_odds': mean_dlo(path / 'teacher_forced_dlo.csv')}
    for condition in ('original', 'stretched'):
        groups = [r['samples'] for r in cases if r['condition'] == condition]
        assert len(groups) == 100 and all(len(group) == 4 for group in groups)
        result[f'pose_f1_{condition}'] = mean(s['pose_f1'] for group in groups for s in group)
        result[f'exact_at_4_{condition}'] = mean(any(s['exact'] for s in group) for group in groups)
    if layout == 'dfs':
        metrics = load(path / 'metrics.json')
        for name, key in [('natural', 'physical'), ('no_eos', 'no_eos')]:
            assert metrics[key]['samples'] == 64
            result[f'{name}_valid_length'] = metrics[key]['valid_length']
            result[f'{name}_collision_free_length'] = metrics[key]['collision_free_length']
    return result


def grid_rows(root):
    for model, wd, drop in product(('Qwen', 'BrickNet'), WD, DROPOUT):
        name = f'{model.lower()}_fullg_wd{wd*100:03.0f}_do{drop*100:03.0f}'
        dlo = root / 'dlo_cuda' / f'{name}.json'
        independent = root / 'free' / name / 'summary.json'
        if not (dlo.exists() and independent.exists()):
            continue
        x, y = load(dlo), load(independent)
        if y['n'] != 256:
            continue
        assert x['n'] == 100 and y['archived_n'] == 0 and x['checkpoint'] == y['checkpoint']
        yield {'model': model, 'weight_decay': wd, 'dropout': drop, 'checkpoint': x['checkpoint'],
               'dfs100_delta_log_odds': x['mean'], 'dlo_lower95': x['lower95'], 'dlo_upper95': x['upper95'],
               'no_eos_valid': y['mean'], 'no_eos_lower95': y['lower95'], 'no_eos_upper95': y['upper95'],
               'n': y['n'], 'is_probe': False}


def twocopy_rows(directory):
    conditions = (("original", "原始参照"), ("stretched", "拉伸参照"), ("ablated", "去除重复件"))
    for size, filename, setting in (
        ("0.6B", "scored.0.6B.json", "matched_G_to_G_minus_M"),
        ("1.7B", "scored.1.7B.json", "matched_G_to_G_minus_M"),
        ("4B", "4B-control-metrics.json", "matched_G_to_G_minus_M"),
        ("4B", "4B-control-metrics.json", "no_demo"),
    ):
        path = directory / filename
        if not path.exists():
            continue
        pairs = defaultdict(dict)
        for row in load(path):
            if row["setting"] == setting:
                assert row["condition"] not in pairs[row["pair"]]
                pairs[row["pair"]][row["condition"]] = row
        assert len(pairs) == 18 and len({r["source"] for pair in pairs.values() for r in pair.values()}) == 18
        assert all(set(pair) == {key for key, _ in conditions} for pair in pairs.values())
        for key, name in conditions:
            rows = [pair[key] for pair in pairs.values()]
            assert all(0 <= r["exact"] <= 1 and abs(r["exact"] * 8 - round(r["exact"] * 8)) < 1e-9 for r in rows)
            yield {
                "label": f"BrickNet {size}" + (" · 无完整示例" if setting == "no_demo" else ""),
                "condition": name,
                "works": len(rows),
                "samples": 8 * len(rows),
                "pose_f1": mean(r["pose_f1"] for r in rows),
                "exact_at_8": mean(r["exact"] > 0 for r in rows),
                "delta_log_odds_vs_original": mean(pair[key]["log_odds"] - pair["original"]["log_odds"]
                                                   for pair in pairs.values()),
            }


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def grid_details(runs, output):
    from complete_grid_metrics import completed_plans, trials

    tested = completed_plans(runs.parent)
    detail = []
    for name, adapters in trials(runs.parent):
        result = tested.get(tuple(adapters))
        if result and (result / "teacher_forced_dlo.csv").exists():
            row = paper_row(result, "dfs", name)
            row.pop("delta_log_odds")
            row["checkpoint"] = str(adapters[-1])
            row["independent_samples_per_mode"] = 64
            detail.append(row)
    write_csv(output / "fullg_grid_details.csv", detail)
    return len(detail)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--grid-details-only', action='store_true')
    args = p.parse_args()
    if args.grid_details_only:
        print(json.dumps({'full_grid_details': grid_details(args.runs, args.output), 'grid_total': 18}))
        return
    rows = []
    for model, label in ARMS.items():
        for layout in ('dfs', 'frontier'):
            root = args.runs / 'restored_paper_eval' / f'{model}_{layout}_64' / 'results' / model
            if (root / 'VERIFIED.json').exists() and (root / 'teacher_forced_dlo.csv').exists():
                rows.append(paper_row(root, layout, label))
    grid = list(grid_rows(args.runs / 'restored_rma_grid_20261201/evaluation'))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'paper_metrics.csv', rows)
    write_csv(args.output / 'fullg_grid.csv', grid)
    detailed = grid_details(args.runs, args.output) if len(grid) == 18 else 0
    twocopy = list(twocopy_rows(args.runs / 'restored_legacy_viewer_inputs/twocopy'))
    write_csv(args.output / 'twocopy_metrics.csv', twocopy)
    if len(grid) == 18:
        from saved_results.scripts import verify_and_plot
        verify_and_plot.ROOT = args.output
        # Reuse the archived plotting function, with the provenance label provided by this run.
        verify_and_plot.plot_sweep(grid, provenance='fresh evaluations', filename='fresh_fullg_sweep')
    print(json.dumps({'evaluated_paper_rows': len(rows), 'fullg_grid_cells': len(grid), 'grid_total': 18,
                      'full_grid_details': detailed, 'twocopy_rows': len(twocopy)}))


if __name__ == '__main__':
    main()

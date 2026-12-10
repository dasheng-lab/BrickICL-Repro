"""Color-aware first-n Success@4. Re-score raw completions without changing them."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

VERSION = 'success4-first-n-part-color-pose-v1'
SEEDS = (20261122, 20261205, 20261219)


def prefix_text(text, n_parts):
    """Keep complete action lines through part n; ignore every later action.

    A final newline is formatting, not a predicted brick. No node/edge tokens
    are repaired. Invalid or incomplete actions within this prefix still fail.
    """
    count = 2 * n_parts - 1
    lines = text.split('\n')
    if lines[-1] == '':
        lines.pop()
    if count < 1 or len(lines) < count:
        return None
    return '\n'.join(lines[:count]) + '\n'


def match_all(parts, poses, target_parts, target_poses, same_pose):
    """One-to-one set matching: part ID, color ID and symmetry-aware pose."""
    n = len(target_parts)
    if n == 0:
        raise ValueError('Zero-length target is not an eligible benchmark example')
    if len(parts) != n:
        return False
    ok = np.zeros((n, n), dtype=np.int8)
    for i, (part, transform) in enumerate(zip(parts, poses, strict=True)):
        for j, (target, target_transform) in enumerate(zip(target_parts, target_poses, strict=True)):
            if (part.part_id == target.part_id and part.color == target.color
                    and same_pose(part.part_id, transform, target_transform)):
                ok[i, j] = 1
    return int(ok[linear_sum_assignment(-ok)].sum()) == n


def score_one(row, completion):
    from bricknet import parse_sample, tree_to_graph, decode_graph
    from brickicl.eval.match import same_pose

    cut = row['n_prefix']
    assert row['prime'] == 1, 'This paper supplies the first target brick'
    ref = parse_sample(row['prefix'] + row['target_' + row['expected']])
    assert ref.error is None, ref.error
    target = ref.tree.parts[cut:]
    n = len(target)
    assert n > 0
    text = prefix_text(row['prefix'] + completion, cut + n)
    if text is None:
        return {'success': False, 'reason': 'too_short', 'target_parts': n}
    pred = parse_sample(text)
    if pred.error is not None or len(pred.tree.parts) != cut + n:
        return {'success': False, 'reason': 'invalid_first_n', 'target_parts': n,
                'prefix_parse_error': pred.error}
    ref_pose = decode_graph(tree_to_graph(ref.tree))[cut:]
    pred_pose = decode_graph(tree_to_graph(pred.tree))[cut:]
    matched = match_all(pred.tree.parts[cut:], pred_pose, target, ref_pose, same_pose)
    return {'success': matched, 'reason': 'matched' if matched else 'part_color_pose_mismatch',
            'target_parts': n}


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs', required=True, type=Path)
    ap.add_argument('--raw', required=True, type=Path, help='Directory containing seed-N.jsonl')
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    inputs = {r['id']: r for r in read_rows(args.inputs)}
    sources = sorted({r['source_key'] for r in inputs.values()})
    assert len(inputs) == 200 and len(sources) == 100
    assert len({(r['source_key'], r['condition']) for r in inputs.values()}) == 200
    for r in inputs.values():
        assert r['prefix_sha256'] == hashlib.sha256(r['prefix'].encode()).hexdigest()
    output = []
    per_seed = {}
    matrices = {c: [] for c in ('original', 'stretched')}
    for seed in SEEDS:
        rows = read_rows(args.raw / f'seed-{seed}.jsonl')
        assert len(rows) == 200 and {r['id'] for r in rows} == set(inputs)
        scores = {}
        for r in rows:
            inp = inputs[r['id']]
            assert r['seed'] == seed and r['prefix_sha256'] == inp['prefix_sha256']
            assert r['condition'] == inp['condition'] and r['source_key'] == inp['source_key']
            assert len(r['samples']) == 4
            samples = [score_one(inp, sample['text']) for sample in r['samples']]
            success = any(s['success'] for s in samples)
            scores[inp['source_key'], inp['condition']] = success
            output.append({'id': r['id'], 'seed': seed, 'success_at_4': success, 'samples': samples})
        per_seed[seed] = {}
        for c in matrices:
            vals = [scores[s, c] for s in sources]
            matrices[c].append(vals)
            per_seed[seed][c] = 100 * float(np.mean(vals))
    draws = np.random.default_rng(20261205).integers(0, 100, size=(10000, 100))
    summary = {'metric': VERSION, 'given_first': True, 'color': True, 'pose_tolerance_ldu': 3,
               'samples_per_work_per_seed': 4, 'seeds': list(SEEDS), 'works': 100,
               'input_sha256': hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
               'per_seed_percent': per_seed, 'success_at_4_percent': {}, 'paired_work_bootstrap_ci95': {}}
    for c, vals in matrices.items():
        means = np.asarray(vals).mean(axis=0) * 100
        summary['success_at_4_percent'][c] = float(means.mean())
        summary['paired_work_bootstrap_ci95'][c] = np.quantile(means[draws].mean(axis=1), [.025, .975]).tolist()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'success4.json').write_text(json.dumps(summary, indent=2) + '\n')
    (args.output / 'success4-per-work.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in output))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

"""Run paper model recipes and aggregate fresh predictions for the figure builders."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')


def interval(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return [None, None]
    draws = np.random.default_rng(20261205).integers(0, len(values), (10000,len(values)))
    return np.quantile(values[draws].mean(1), [.025,.975]).tolist()


def completion_metrics(scored):
    from brickicl.evaluation import log_odds
    all_rows = [r for file in scored for r in read(file)['rows']]
    result = {'pose_f1':{}, 'success_at_4_percent':{}, 'completion_ci95':{}}
    for condition in ['original','stretched']:
        works = {}
        for row in all_rows:
            if row['condition'] == condition:
                works.setdefault(row['source_key'], []).append(row)
        result['completion_ci95'][condition] = {}
        for key, output, scale in [('pose_f1','pose_f1',1),('success_at_4','success_at_4_percent',100)]:
            values = [scale * np.mean([row[key] for row in repeats]) for repeats in works.values()]
            result[output][condition] = float(np.mean(values))
            result['completion_ci95'][condition][output] = interval(values)
    # Teacher-forced probabilities are deterministic; use one decoding seed.
    prediction = rows(scored[0].with_name('predictions.jsonl'))
    paired = {}
    for row in prediction:
        if 'target_logp' in row:
            paired.setdefault(row['source_key'], {})[row['condition']] = log_odds(row['target_logp'])
    paired = [v for v in paired.values() if set(v)=={'original','stretched'}]
    if paired:
        differences = [v['stretched']-v['original'] for v in paired]
        result.update(delta_log_odds=float(np.mean(differences)), delta_ci95=interval(differences),
            log_odds={c:float(np.mean([v[c] for v in paired])) for c in ['original','stretched']})
    return result


def generation_metrics(files):
    data = [r for path in files for r in read(path)['rows']]
    result = {'samples':len(data), 'starters':len({r['id'] for r in data}),
              'collision_coverage':sum(r['collision_free_length'] is not None for r in data)}
    for key in ['valid_length','collision_free_length']:
        starters = {}
        values = []
        for row in data:
            if row[key] is not None:
                values.append(row[key])
                starters.setdefault(row['id'], []).append(row[key])
        result[key] = {'mean':float(np.mean(values)) if values else None,
                       'ci95_starter_bootstrap':interval([np.mean(v) for v in starters.values()])}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True, help='Paired DFS completion JSONL')
    parser.add_argument('--frontier', type=Path, help='Optional paired frontier-order completion JSONL')
    parser.add_argument('--starters', type=Path, required=True, help='Shared single-brick prefixes for independent generation')
    parser.add_argument('--output', type=Path, default=Path('runs/evaluation'))
    parser.add_argument('--recipes', nargs='+', help='Subset of paper recipe names; default: all main paper models')
    parser.add_argument('--weights-root', type=Path)
    parser.add_argument('--seeds', nargs='+', type=int, default=[20261122,20261205,20261219])
    parser.add_argument('--completion-tokens', type=int, default=2048)
    parser.add_argument('--generation-tokens', type=int, default=6400)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    specs = read(repo/'configs/paper.json')
    selected = [s for s in specs if args.recipes is None or s['recipe'] in args.recipes]
    if args.recipes and set(args.recipes) - {s['recipe'] for s in specs}:
        parser.error('Unknown paper recipe in --recipes')
    if not selected:
        parser.error('No model recipes selected')
    from brickicl.weights import resolve_recipe
    resolved = {s['recipe']:resolve_recipe(s['recipe'], args.weights_root) for s in selected}
    frontier = {'bricknet_plain','bricknet_sla','bricknet_grpo'}
    records = []

    def run(command):
        subprocess.run([sys.executable, '-m','brickicl',*map(str,command)], check=True)

    def generate(recipe, inputs, output, count, seed, tokens, no_eos=False):
        command = ['generate','--recipe',recipe,'--input',inputs,'--output',output,
                   '--samples',count,'--seed',seed,'--max-new-tokens',tokens]
        if args.weights_root:
            command += ['--weights-root',args.weights_root]
        if no_eos:
            command += ['--no-eos']
        run(command)

    for spec in selected:
        recipe, arm = spec['recipe'], spec['arm']
        modes = {}
        for mode in ['natural','no_eos']:
            files = []
            for seed in args.seeds:
                folder = args.output/'generation'/recipe/mode/str(seed)
                prediction = folder/'predictions.jsonl'
                generate(recipe,args.starters,prediction,1,seed,args.generation_tokens,mode=='no_eos')
                score = folder/'scores.json'
                run(['independent','--predictions',prediction,'--output',score])
                files.append(score)
            modes[mode] = generation_metrics(files)
        orders = [('dfs',args.inputs)]
        if args.frontier and recipe in frontier:
            orders.append(('frontier',args.frontier))
        for order, inputs in orders:
            files = []
            for seed in args.seeds:
                folder = args.output/'completion'/order/recipe/str(seed)
                prediction = folder/'predictions.jsonl'
                generate(recipe,inputs,prediction,4,seed,args.completion_tokens)
                score = folder/'scores.json'
                run(['evaluate','--predictions',prediction,'--output',score])
                files.append(score)
            base, adapters = resolved[recipe]
            record = {'arm':arm,'recipe':recipe,'order':order,'state':'complete',
                      'checkpoint':adapters[-1] if adapters else base,'generation':modes,
                      **completion_metrics(files)}
            records.append(record)
            save(args.output/'all_results.json',records)
    print('Aggregate results:',args.output/'all_results.json')


if __name__ == '__main__':
    main()

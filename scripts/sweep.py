"""Materialize or run the paper's regularization and supervision studies."""
import argparse
import copy
import itertools
import json
from pathlib import Path
import subprocess
import sys


def configurations(study, families, repo):
    experiments = json.loads((repo/'configs/experiments.json').read_text())
    for family in families:
        base = json.loads((repo/f'configs/training/{family}-full-g.json').read_text())
        settings = []
        if study == 'regularization':
            grid = experiments[study]
            for decay, dropout in itertools.product(grid['weight_decay'], grid['lora_dropout']):
                settings.append((f'wd{decay:g}-dropout{dropout:g}', {'weight_decay': decay}, {'dropout':dropout}))
        elif study == 'learning_rate':
            for rate in experiments[study][family]:
                settings.append((f'lr{rate:g}', {'lr':rate, 'max_steps':experiments[study]['max_steps']}, {}))
        else:
            for regime in experiments['supervision']['regimes']:
                values = {'weight_g': 1. if regime=='full_g' else 0. if regime=='m_only' else .75,
                          'max_steps':experiments['supervision']['max_steps']}
                if regime in ('mixed_3g_1m', 'g_then_m'):
                    values['regime'] = regime
                settings.append((regime, values, {}))
        for suffix, values, lora in settings:
            config = copy.deepcopy(base)
            config.update(values)
            config['lora'].update(lora)
            config['name'] = f'{family}-{study}-{suffix}'
            yield config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=['regularization','learning_rate','supervision'])
    parser.add_argument('--family', choices=['bricknet','qwen','both'], default='both')
    parser.add_argument('--output', type=Path, default=Path('runs/sweeps'))
    parser.add_argument('--run', action='store_true', help='Train each configuration sequentially on the selected CUDA device')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    families = ['bricknet','qwen'] if args.family=='both' else [args.family]
    for config in configurations(args.study, families, repo):
        folder = args.output/config['name']
        folder.mkdir(parents=True, exist_ok=True)
        config['output_dir'] = str(folder/'training')
        path = folder/'config.json'
        if path.exists() and json.loads(path.read_text()) != config:
            parser.error(f'An existing configuration differs: {path}')
        path.write_text(json.dumps(config, indent=2)+'\n')
        print(path)
        if args.run:
            subprocess.run([sys.executable, str(repo/'scripts/train.py'), '--config', str(path), '--resume'], check=True)


if __name__ == '__main__':
    main()

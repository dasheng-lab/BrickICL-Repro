"""Train a supervised model using an explicit experiment configuration."""
import argparse
import json
from pathlib import Path


def load_config(path):
    from brickicl.training.supervised import file_hash
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    cfg['data'] = {key: str(Path(value).resolve()) for key, value in cfg['data'].items()}
    for key in ['schedule', 'dev_selection', 'output_dir']:
        cfg[key] = str(Path(cfg[key]).resolve())
    cfg['schedule_sha256'] = file_hash(Path(cfg['schedule']))
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check', action='store_true', help='Verify paired caches and schedule without loading a model')
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    from brickicl.training.supervised import train, verified_inputs
    cfg = load_config(args.config)
    if args.max_steps is not None:
        if args.max_steps < 1:
            parser.error('--max-steps must be positive')
        cfg['max_steps'] = args.max_steps
    if args.output:
        cfg['output_dir'] = str(args.output.resolve())
    if args.check:
        verified_inputs(cfg)
        print('Paired token caches and training schedule verified.')
    else:
        train(cfg, args.resume)


if __name__ == '__main__':
    main()

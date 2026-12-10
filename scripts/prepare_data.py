"""Prepare RMA or assembly-order training inputs from an authorized BrickNet dataset."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='kind', required=True)
    rma = sub.add_parser('rma', help='Construct repeated modules and paired M-only/Full-G token caches')
    rma.add_argument('--output', type=Path, default=Path('data/rma'))
    rma.add_argument('--captions', type=Path, required=True, help='Local source-id to screened-caption JSON mapping')
    rma.add_argument('--workers', type=int, default=8)
    rma.add_argument('--data', type=Path, default=os.environ.get('BRICKNET_DATA'))
    rma.add_argument('--tokenizer', default=os.environ.get('BRICKICL_TOKENIZER','Qwen/Qwen3-0.6B'))
    order = sub.add_parser('order', help='Construct Plain/SLA views with disjoint source pools')
    order.add_argument('--output', type=Path, default=Path('data/order'))
    order.add_argument('--workers', type=int, default=8)
    order.add_argument('--data', type=Path, default=os.environ.get('BRICKNET_DATA'))
    args = parser.parse_args()
    if args.data is None or not (args.data/'dataset').is_dir():
        parser.error('Set BRICKNET_DATA or --data to a directory containing dataset/')
    repo = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ | {'BRICKNET_DATA':str(args.data.resolve()), 'BRICKICL_RMA_ROOT':str(output)}

    def run(path, *arguments):
        subprocess.run([sys.executable, str(repo/path), *map(str, arguments)], env=env, check=True, cwd=repo)

    if args.kind == 'rma':
        from transformers import AutoTokenizer
        env['BRICKICL_TOKENIZER'] = args.tokenizer
        AutoTokenizer.from_pretrained(args.tokenizer)
        caption = output/'captions.json'
        if args.captions.resolve() != caption:
            shutil.copy2(args.captions, caption)
        for pool in ['sft', 'pt']:
            run('scripts/train/rma/structural/build_structures.py', '--pool', pool, '--workers', args.workers)
        run('scripts/train/rma/structural/assemble.py')
        run('scripts/train/rma/structural/prepare_training.py')
    else:
        for name, models, offset in [('train',10000,0),('dev',300,10000)]:
            run('scripts/train/assembly_order/data_construction/build_data.py', '--split','sft',
                '--seed',0,'--models',models,'--offset',offset,'--workers',args.workers,'--out',output/name)
        run('scripts/train/assembly_order/data_construction/verify_data.py', output/'train', output/'dev')


if __name__ == '__main__':
    main()

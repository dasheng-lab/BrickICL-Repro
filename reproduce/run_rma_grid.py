"""Run one archived Full-G grid setting against the verified historical split."""

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import focused_eval
import train_queue


VALUES_WD = (.01, .05, .10)
VALUES_DROP = (.05, .10, .15)
PUBLISHED_RUNS = {
    (.05, .10): ('qwen3_fullg_reg_20261119', 1500),
    (.10, .15): ('qwen3_fullg_reg_wd010_do015_20261121', 1000),
}


def train_published_regularization(name, baseline, output):
    source = Path(__file__).parent / 'qwen_regularized_original' / name
    root = output / 'archived_code'
    original = root / name
    original.mkdir(parents=True, exist_ok=True)
    old_baseline = root / 'qwen3_direct_pt_20261117'
    try:
        old_baseline.symlink_to(baseline, target_is_directory=True)
    except FileExistsError:
        if old_baseline.resolve() != baseline.resolve():
            raise
    for filename in ('train.py', 'prepare.py', 'bricknet_runtime.py', 'data.py'):
        shutil.copyfile(source / filename, original / filename)
    trial = original / 'training/Full_G_reg'
    if not (trial / 'COMPLETED.json').exists():
        subprocess.run([sys.executable, '-u', str(original / 'prepare.py')], check=True)
        subprocess.run([sys.executable, '-u', str(original / 'train.py'), '--config',
                        str(trial / 'config.json'), '--resume'], check=True)
    assert json.loads((trial / 'COMPLETED.json').read_text())['optimizer_steps'] == 2188
    return trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('qwen', 'bricknet'))
    parser.add_argument('weight_decay', type=float, choices=VALUES_WD)
    parser.add_argument('dropout', type=float, choices=VALUES_DROP)
    args = parser.parse_args()
    project = Path(os.environ['BRICKICL_PROJECT'])
    recovery = Path(os.environ['BRICKICL_RECOVERY'])
    audit_log = recovery / 'paper-rma-rebuild.log'
    if 'Rebuilt RMA input files and tokenized split statistics match the archived run.' not in audit_log.read_text():
        raise RuntimeError('The reconstructed RMA split is still awaiting archived verification')
    train_queue.ROOT = project / 'runs/restored_rma_grid_20261201'
    train_queue.STRUCTURAL = project / 'runs/restored_paper_rma_20261201/runs/structural_20261114'
    train_queue.BG = train_queue.STRUCTURAL / 'training/PT_G'
    train_queue.BM = train_queue.STRUCTURAL / 'training/PT_M'
    train_queue.REG = project / 'runs/restored_qwen_20261201/source/scripts/train/qwen/baseline'
    train_queue.QG = train_queue.REG / 'training/Full_G'

    key = f'{args.model}_fullg_wd{args.weight_decay*100:03.0f}_do{args.dropout*100:03.0f}'
    bricknet = args.model == 'bricknet'
    origin = train_queue.BG if bricknet else train_queue.QG
    setting = (args.weight_decay, args.dropout)
    published = PUBLISHED_RUNS.get(setting) if not bricknet else None
    if published:
        trial = train_published_regularization(published[0], train_queue.REG, train_queue.ROOT)
    elif setting == (.01, .05):
        trial = origin
        assert (trial / 'COMPLETED.json').exists()
    else:
        job = {'name': key, 'origin': origin, 'weight_g': 1.,
               'weight_decay': args.weight_decay, 'dropout': args.dropout}
        train_queue.JOBS = [job]
        trial = train_queue.ROOT / 'trials' / key
        if not (trial / 'completion.json').exists():
            train_queue.train(job, float('inf'))
        assert json.loads((trial / 'completion.json').read_text())['state'] == 'completed'
    best = Path(json.loads((trial / 'best.json').read_text())['path'])
    adapters = [project / 'models/BrickNet-0.6B-PT'] if bricknet else []
    spec = {'arm': key, 'base': str(project / 'models/Qwen3-0.6B'),
            'adapters': list(map(str, adapters + [best])), 'checkpoint': str(best),
            'local_weight_sha256': {
                str(path): focused_eval.digest(path / 'adapter_model.safetensors')
                for path in adapters + [best]
            }}
    focused_eval.ROOT = train_queue.ROOT / 'evaluation'
    focused_eval.ORIGINAL = project / 'runs/restored_paper_eval/frozen_official_dfs_64'
    focused_eval.specs = lambda: {key: spec}
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    focused_eval.dlo(key, 'cuda')
    gc.collect()
    torch.cuda.empty_cache()
    focused_eval.free(key, 256)
    if published:
        prior = published[1]
        checkpoint = trial / f'checkpoint-{prior:06d}'
        subprocess.run([sys.executable, '-u', str(Path(__file__).with_name('run_paper_eval.py')),
                        f'qwen_regularized_{prior}', '--adapter', str(checkpoint)], check=True)


if __name__ == '__main__':
    main()

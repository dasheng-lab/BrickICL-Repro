#!/usr/bin/env python3
"""Compute paper Delta log-odds and expanded NoEOSValid for frozen sweep checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
SWEEP = RUNS / 'fullg_hparam_48h_20261125'
ORIGINAL = RUNS / 'eval100_official_dfs_20261122'
REG = RUNS / 'qwen3_fullg_reg_20261119/training/Full_G_reg'
BRICK = RUNS / 'structural_20261114/training/PT_G'
ARCHIVE = ['direct_g', 'regularized_g', 'regularized_g_wd010_do015', 'fullg_pt', 'direct_m', 'post_pt']
NEW = ['qwen_fullg_wd001_do010', 'qwen_fullg_wd005_do005',
       'bricknet_fullg_wd005_do005', 'bricknet_fullg_wd001_do010',
       'qwen_g2000_to_m2188', 'bricknet_g750_to_m1000',
       'qwen_mixed_g25', 'bricknet_mixed_g25', 'qwen_mixed_g10', 'bricknet_mixed_g10']


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def specs():
    plan = read(ORIGINAL / 'plan.json')
    old = {s['arm']: s for s in plan['models']}
    result = {name: old[name] for name in ARCHIVE}

    def with_checkpoint(name, base_arm, path):
        base = old[base_arm]
        ckpt = str(path)
        adapters = base['adapters'][:-1] + [ckpt]
        result[name] = {'arm': name, 'base': base['base'], 'adapters': adapters, 'checkpoint': ckpt,
                        'local_weight_sha256': {ckpt: digest(path / 'adapter_model.safetensors')}}

    for name in NEW:
        folder = SWEEP / 'trials' / name
        complete = folder / 'completion.json'
        if not complete.exists() or read(complete)['state'] != 'completed':
            continue
        marker = 'latest.json' if '_to_m' in name else 'best.json'
        base_arm = 'regularized_g' if name.startswith('qwen') else 'fullg_pt'
        with_checkpoint(name, base_arm, Path(read(folder / marker)['path']))

    for step in (2000, 2188):
        with_checkpoint(f'qwen_g{step}', 'regularized_g', REG / f'checkpoint-{step:06d}')
    for step in (750, 1000):
        with_checkpoint(f'bricknet_g{step}', 'fullg_pt', BRICK / f'checkpoint-{step:06d}')
    return result


def load(spec, device):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(int(os.environ.get('BRICKICL_EVAL_THREADS', '6')) if device == 'cpu' else 2)
    if device == 'cuda':
        while True:
            usage = subprocess.check_output([
                'nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'], '--query-gpu=memory.used,utilization.gpu',
                '--format=csv,noheader,nounits',
            ], text=True).strip()
            memory, utilization = map(int, usage.split(','))
            if memory < 12_000 and utilization < 30:
                break
            time.sleep(30)
        torch.backends.cuda.matmul.allow_tf32 = True
    model = AutoModelForCausalLM.from_pretrained(spec['base'], dtype=torch.bfloat16, device_map={'': device},
                                               attn_implementation='sdpa', local_files_only=True)
    for adapter in spec['adapters']:
        if adapter in spec.get('local_weight_sha256', {}):
            assert digest(Path(adapter) / 'adapter_model.safetensors') == spec['local_weight_sha256'][adapter]
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True).merge_and_unload()
    tokenizer = AutoTokenizer.from_pretrained(spec['base'], local_files_only=True)
    return model.eval(), tokenizer


def interval(values, seed):
    import numpy as np
    x = np.asarray(values, dtype=float)
    draws = np.random.default_rng(seed).integers(len(x), size=(10000, len(x)))
    q = np.quantile(x[draws].mean(axis=1), [.025, .975])
    return {'mean': float(x.mean()), 'lower95': float(q[0]), 'upper95': float(q[1]),
            'n': len(x), 'sd': float(x.std(ddof=1))}


def dlo(name, device):
    import torch

    dest = ROOT / f'dlo_{device}' / f'{name}.json'
    if dest.exists():
        return
    spec = specs()[name]
    inputs = ORIGINAL / 'p1_inputs.jsonl'
    assert digest(inputs) == read(ORIGINAL / 'plan.json')['input_sha256']
    rows = [json.loads(s) for s in inputs.read_text().splitlines()]
    model, tok = load(spec, device)
    cases = {}
    started = time.monotonic()
    with torch.inference_mode():
        for i, r in enumerate(rows):
            prefix = tok.encode(r['prefix'], add_special_tokens=False)
            target = tok.encode(r['target_long'], add_special_tokens=False)
            assert target and tok.eos_token_id not in target
            assert tok.decode(prefix + target, clean_up_tokenization_spaces=False) == r['prefix'] + r['target_long']
            target.append(tok.eos_token_id)
            ids = torch.tensor([prefix + target], device=device)
            logits = model(ids[:, :-1], use_cache=False, logits_to_keep=len(target)).logits[0].float()
            logp = -torch.nn.functional.cross_entropy(logits, ids[0, len(prefix):], reduction='none').double().sum().item()
            assert math.isfinite(logp) and logp < 0
            cases.setdefault(r['source_key'], {})[r['condition']] = logp - math.log(-math.expm1(logp))
            if (i + 1) % 50 == 0:
                print('DLO', name, i + 1, round(time.monotonic() - started), flush=True)
    assert len(cases) == 100 and all(set(v) == {'original', 'stretched'} for v in cases.values())
    paired = {k: v['stretched'] - v['original'] for k, v in sorted(cases.items())}
    save(dest, interval(list(paired.values()), 20261123) | {'device': device, 'checkpoint': spec['checkpoint'], 'paired': paired})


def archived_free(name, spec):
    old = RUNS / 'no_eos_eval_20261120'
    if name.endswith('wd010_do015'):
        old = RUNS / 'qwen3_fullg_reg_wd010_do015_eval_20261121/no_eos'
    f = old / 'results' / name / 'free_no_eos.scored.jsonl'
    if name not in ARCHIVE or not f.exists():
        return []
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    if len(rows) != 64 or any(r.get('adapters') != spec['adapters'] or r.get('eos_emitted') is not False for r in rows):
        return []
    return [r['valid_length'] for r in rows]


def free(name, total):
    import torch
    from transformers import LogitsProcessor

    sys.path.insert(0, str(ORIGINAL))
    from reference_scoring import physical_row

    class BlockEOS(LogitsProcessor):
        def __init__(self, ids):
            self.ids = ids

        def __call__(self, input_ids, scores):
            scores[:, self.ids] = -float('inf')
            return scores

    spec = specs()[name]
    dest = ROOT / 'free' / name
    values = archived_free(name, spec)
    archived = len(values)
    if (dest / 'summary.json').exists() and read(dest / 'summary.json')['n'] >= total:
        return
    if archived == total:
        save(dest / 'summary.json', interval(values, 20261126) | {'archived_n': archived, 'checkpoint': spec['checkpoint']})
        return
    model, tok = load(spec, 'cuda')
    model.config.use_cache = True
    eos = model.generation_config.eos_token_id
    forbidden = sorted(set(([eos] if isinstance(eos, int) else list(eos or [])) + [tok.eos_token_id]))
    gcfg = copy.deepcopy(model.generation_config)
    gcfg.eos_token_id = gcfg.forced_eos_token_id = None
    gcfg.pad_token_id = tok.eos_token_id
    prompt = tok.encode('a', add_special_tokens=False)
    for offset in range(archived, total, 32):
        path = dest / f'batch_{offset:03d}.json'
        if path.exists():
            new = read(path)['lengths']
        else:
            ids = torch.tensor([prompt] * 32, device='cuda')
            torch.manual_seed(offset)
            with torch.inference_mode():
                output = model.generate(ids, attention_mask=torch.ones_like(ids), generation_config=gcfg,
                                        max_new_tokens=4096, do_sample=True, temperature=1., top_k=20, top_p=.95,
                                        logits_processor=[BlockEOS(forbidden)])
            new = []
            for tokens in output[:, ids.shape[1]:].cpu().tolist():
                assert len(tokens) == 4096 and not set(forbidden).intersection(tokens)
                score = physical_row({'text': 'a' + tok.decode(tokens, skip_special_tokens=True)})
                new.append(score['valid_length'])
            assert all(0 <= x <= 100 for x in new)
            save(path, {'seed': offset, 'forbidden_eos_ids': forbidden, 'lengths': new})
        assert len(new) == 32
        values.extend(new)
        save(dest / 'summary.json', interval(values, 20261126) | {'archived_n': archived, 'checkpoint': spec['checkpoint']})
        print('NOEOS', name, len(values), round(sum(values) / len(values), 3), flush=True)


def queue(kind):
    lock = (ROOT / f'{kind}.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def invoke(name, mode, *extras):
        with (ROOT / f'{mode}_{name}.log').open('a') as log:
            code = subprocess.call([sys.executable, '-u', __file__, mode, '--arm', name, *extras],
                                   stdout=log, stderr=subprocess.STDOUT)
        print(mode, name, code, flush=True)
        return [name, code]

    if kind == 'cpu':
        names = [name for name in specs() if name not in ARCHIVE or name == 'regularized_g']
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda name: invoke(name, 'dlo', '--device', 'cpu'), names))
        save(ROOT / 'cpu_complete.json', results)
        return

    while read(SWEEP / 'queue_status.json')['state'] != 'finished':
        pid = read(SWEEP / 'queue_status.json')['pid']
        if not Path(f'/proc/{pid}').exists():
            break
        time.sleep(30)
    names = specs()
    dlo_results = [invoke(name, 'dlo', '--device', 'cuda') for name in names if name not in ARCHIVE or name == 'regularized_g']
    save(ROOT / 'gpu_dlo_complete.json', dlo_results)
    # First obtain a common 64-draw result for every new checkpoint, then expand.
    free_results = [[invoke(name, 'free', '--samples', str(n)) for name in names] for n in (64, 256)]
    save(ROOT / 'gpu_complete.json', {'dlo': dlo_results, 'free': free_results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['cpu', 'gpu', 'dlo', 'free', 'plan'])
    parser.add_argument('--arm')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--samples', type=int, choices=[64, 256], default=256)
    args = parser.parse_args()
    if args.mode == 'plan':
        print(json.dumps({name: s['checkpoint'] for name, s in specs().items()}, indent=2))
    elif args.mode == 'dlo':
        dlo(args.arm, args.device)
    elif args.mode == 'free':
        free(args.arm, args.samples)
    else:
        queue(args.mode)

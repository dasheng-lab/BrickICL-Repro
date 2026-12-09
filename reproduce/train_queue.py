#!/usr/bin/env python3
"""Single-GPU regularization, mixed supervision and curriculum experiments."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
RUNS = REPO / 'runs'
STRUCTURAL = RUNS / 'structural_20261114'
RAW = RUNS / 'qwen3_direct_pt_20261117'
REG = RUNS / 'qwen3_fullg_reg_20261119'
QG = REG / 'training/Full_G_reg'
QM = RAW / 'training/M_only'
BG = STRUCTURAL / 'training/PT_G'
BM = STRUCTURAL / 'training/PT_M'
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']

# Two required single-variable perturbations per backbone, one mixed run each,
# and matched continuation experiments. The last two run only if time permits.
JOBS = [
    dict(name='qwen_g2000_to_m2188', origin=QG, weight_g=0.0, switch=2000, end=2188),
    dict(name='qwen_fullg_wd001_do010', origin=QG, weight_g=1.0, weight_decay=0.01),
    dict(name='bricknet_fullg_wd005_do005', origin=BG, weight_g=1.0, weight_decay=0.05),
    dict(name='qwen_mixed_g25', origin=QM, weight_g=0.25),
    dict(name='bricknet_mixed_g25', origin=BM, weight_g=0.25),
    dict(name='qwen_fullg_wd005_do005', origin=QG, weight_g=1.0, dropout=0.05),
    dict(name='bricknet_fullg_wd001_do010', origin=BG, weight_g=1.0, dropout=0.10),
    dict(name='bricknet_g750_to_m1000', origin=BG, weight_g=0.0, switch=750, end=1000),
    dict(name='qwen_mixed_g10', origin=QM, weight_g=0.10, min_hours=7.0),
    dict(name='bricknet_mixed_g10', origin=BM, weight_g=0.10, min_hours=6.0),
]


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str) + '\n')
    tmp.replace(path)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checkpoint_path(run, step):
    return run / f'checkpoint-{step:06d}'


def baseline_config(job):
    cfg = read(job['origin'] / 'config.json')
    cfg = cfg.get('training', cfg)
    if 'lr' in job:
        cfg['lr'] = job['lr']
    if 'weight_decay' in job:
        cfg['weight_decay'] = job['weight_decay']
    if 'dropout' in job:
        cfg['lora']['dropout'] = job['dropout']
    return cfg


def verified_inputs():
    g, m = read(BG / 'config.json'), read(BM / 'config.json')
    data = {}
    for label, cfg in [('G', g), ('M', m)]:
        root = data[label] = Path(cfg['data_dir'])
        assert file_hash(root / 'READY.json') == cfg['ready_sha256']
        assert read(root / 'READY.json')['cross_split_overlap'] == 0
        for name, digest in cfg['cache_sha256'].items():
            if not Path(name).name.startswith('test.'):
                assert file_hash(root / name) == digest, root / name
    schedule = Path(g['schedule'])
    assert file_hash(schedule) == g['schedule_sha256']
    for job in JOBS:
        cfg = baseline_config(job)
        assert Path(cfg['schedule']).resolve() == schedule.resolve()
        assert g['schedule_sha256'] == cfg['schedule_sha256']
        assert cfg['micro_batch'] == 4 and cfg['gradient_accumulation'] == 8 and cfg['draws'] == 70000
        assert Path(cfg['dev_selection']).resolve() == Path(g['dev_selection']).resolve()
        if 'switch' in job:
            for step in (job['switch'], job['end']):
                candidate = checkpoint_path(job['origin'], step)
                assert (candidate / 'adapter_model.safetensors').is_file()
            assert (checkpoint_path(job['origin'], job['switch']) / 'training_state.pt').is_file()
    return data, schedule


def load_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def check_alignment(data):
    for split in ('train', 'dev'):
        for pool in ('v2', 'v3'):
            keys = []
            for objective in ('G', 'M'):
                rows = load_rows(data[objective] / pool / f'{split}.index.jsonl')
                keys.append([(row['id'], row['geometry_id'], row['source_family']) for row in rows])
            assert keys[0] == keys[1], (pool, split, 'unpaired cache indices')


def load_model(cfg):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = read(REG / 'BASE_PROVENANCE.json')
    assert base['verified'] and file_hash(Path(base['model_directory']) / 'model.safetensors') == base['expected_model_sha256']
    base_path = base['model_directory'] if not cfg['initial_adapters'] else 'Qwen/Qwen3-0.6B'
    model = AutoModelForCausalLM.from_pretrained(
        base_path, dtype=torch.bfloat16, device_map={'': 'cuda'},
        attn_implementation='sdpa', local_files_only=True,
    )
    for adapter in cfg['initial_adapters']:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True).merge_and_unload()
    torch.manual_seed(cfg['seed'])
    lora = cfg['lora']
    model = get_peft_model(model, LoraConfig(
        r=lora['rank'], lora_alpha=lora['alpha'], lora_dropout=lora['dropout'],
        task_type='CAUSAL_LM', target_modules=TARGETS,
    ))
    model.config.use_cache = False
    if cfg['gradient_checkpointing']:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    return model, tokenizer


def read_state(path, model, optimizer, scheduler, cfg):
    import numpy as np
    import torch
    from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

    set_peft_model_state_dict(model, load_peft_weights(str(path), device='cuda'))
    state = torch.load(path / 'training_state.pt', map_location='cpu', weights_only=False)
    assert state['schedule_sha256'] == cfg['schedule_sha256']
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    torch.set_rng_state(state['torch_rng'])
    torch.cuda.set_rng_state_all(state['cuda_rng'])
    random.setstate(state['random_rng'])
    np.random.set_state(state['numpy_rng'])
    return state['step'], state['next_micro']


def train(job, deadline, smoke=False, resume=False):
    import numpy as np
    import torch
    from transformers import get_cosine_schedule_with_warmup

    sys.path.insert(0, str(STRUCTURAL))
    from train import Corpus
    from bricknet_runtime import completion_loss
    from data import CompletionCollator

    cfg = baseline_config(job)
    w = job['weight_g']
    weights = {'M': 1.0 - w, 'G': w}
    regime = job.get('regime')
    if regime not in (None, 'mixed_3g_1m', 'g_then_m'):
        raise ValueError(f'Unknown curriculum: {regime}')
    out = ROOT / ('smoke' if smoke else 'trials') / job['name']
    out.mkdir(parents=True, exist_ok=resume)
    config_record = {'training': cfg, 'experiment': {**job, 'origin': str(job['origin'])}}
    if (out / 'config.json').exists():
        if read(out / 'config.json') != config_record:
            raise ValueError(f'Checkpoint configuration changed in {out}')
    else:
        write(out / 'config.json', config_record)
    data, schedule = verified_inputs()
    batches = load_rows(schedule)
    dev_refs = read(Path(cfg['dev_selection']))
    if smoke:
        dev_refs = [next(row for row in dev_refs if row['dataset'] == name) for name in ('v2', 'v3')]
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(2)
    if cfg.get('initialization') == 'RAW_QWEN3':
        torch.backends.cuda.matmul.allow_tf32 = True
    model, tokenizer = load_model(cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    expected = {16: 10_092_544, 64: 40_370_176}
    assert sum(p.numel() for p in trainable) == expected[cfg['lora']['rank']]
    optimizer = torch.optim.AdamW(trainable, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    accum = cfg['gradient_accumulation']
    total_steps = math.ceil(len(batches) / accum)
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(total_steps * cfg['warmup_ratio']), total_steps)
    train_data = {k: Corpus(root, 'train', tokenizer.eos_token_id) for k, root in data.items() if weights[k]}
    dev_data = {k: Corpus(root, 'dev', tokenizer.eos_token_id) for k, root in data.items()}
    collator = CompletionCollator(tokenizer)
    step, start_micro = 0, 0
    if resume and (out / 'latest.json').exists():
        previous = Path(read(out / 'latest.json')['path'])
        step, start_micro = read_state(previous, model, optimizer, scheduler, cfg)
    elif 'switch' in job:
        start = checkpoint_path(job['origin'], job['switch'])
        step, start_micro = read_state(start, model, optimizer, scheduler, cfg)
        assert step == job['switch'] and start_micro == step * accum
    final_step = step + 1 if smoke else job.get('end', total_steps)
    if step == final_step:
        examples = sum(map(len, batches[:start_micro]))
        write(out / 'completion.json', {'state': 'completed', 'step': step, 'examples': examples})
        return

    def loss(refs, corpus):
        batch = {k: v.cuda() for k, v in collator([corpus.item(r) for r in refs]).items()}
        value = completion_loss(model, batch)
        if not torch.isfinite(value):
            raise RuntimeError('Nonfinite cross-entropy')
        return value

    def evaluate():
        model.eval()
        scores = {}
        with torch.no_grad():
            for objective, corpus in dev_data.items():
                pools = []
                for name in ('v2', 'v3'):
                    refs = sorted((r for r in dev_refs if r['dataset'] == name),
                                  key=lambda r: corpus.indices[name][r['row_index']]['length'])
                    values = []
                    for i in range(0, len(refs), cfg['micro_batch']):
                        batch_refs = refs[i:i + cfg['micro_batch']]
                        values.extend([float(loss(batch_refs, corpus))] * len(batch_refs))
                    pools.append(sum(values) / len(values))
                scores[objective] = sum(pools) / len(pools)
        model.train()
        scores['objective'] = sum(weights[k] * scores[k] for k in weights)
        return scores

    best = read(out / 'best.json')['dev']['objective'] if (out / 'best.json').exists() else float('inf')

    def save(next_micro, scores):
        nonlocal best
        cp = checkpoint_path(out, step)
        pending = cp.with_name(cp.name + f'.pending-{os.getpid()}')
        pending.mkdir()
        model.save_pretrained(pending, safe_serialization=True)
        state = dict(step=step, next_micro=next_micro, optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all(), numpy_rng=np.random.get_state(),
                     random_rng=random.getstate(), schedule_sha256=cfg['schedule_sha256'])
        torch.save(state, pending / 'training_state.pt')
        record = dict(step=step, path=str(cp), dev=scores)
        write(pending / 'provenance.json', record | {'initial_adapters': cfg['initial_adapters']})
        pending.rename(cp)
        write(out / 'latest.json', record)
        if scores['objective'] < best:
            best = scores['objective']
            write(out / 'best.json', record)

    examples = sum(map(len, batches[:start_micro]))
    end = job.get('end', total_steps)
    if regime and (end % 4 or accum % 4 or weights != {'M': .25, 'G': .75}):
        raise ValueError('The paired 3:1 schedules require complete groups of four')
    with (out / 'metrics.jsonl').open('a', buffering=1) as metrics:
        def report(event, **values):
            row = {'event': event, 'step': step, 'unix': time.time(), **values}
            print(json.dumps(row), file=metrics, flush=True)
            if event != 'train' or step == 1 or step % 25 == 0:
                print(json.dumps(row), flush=True)
            write(out / 'status.json', row)

        report('baseline_dev', dev=evaluate())
        model.train()
        for i in range(start_micro, min(len(batches), final_step * accum), accum):
            group = batches[i:i + accum]
            count = sum(map(len, group))
            totals = dict.fromkeys(train_data, 0.0)
            optimizer.zero_grad(set_to_none=True)
            for j, refs in enumerate(group):
                effective = weights
                if regime == 'mixed_3g_1m':
                    effective = {'M' if (j + step) % 4 == 3 else 'G': 1.}
                elif regime == 'g_then_m':
                    effective = {'G' if step < 3 * end // 4 else 'M': 1.}
                for k, weight in effective.items():
                    if not weight:
                        continue
                    corpus = train_data[k]
                    value = loss(refs, corpus)
                    (value * (weight * len(refs) / count)).backward()
                    totals[k] += float(value.detach()) * len(refs) / count
                    del value
            torch.nn.utils.clip_grad_norm_(trainable, cfg['max_grad_norm'], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            examples += count
            report('train', loss=totals, lr=scheduler.get_last_lr()[0], examples=examples,
                   peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            budget_stop = time.time() >= deadline - 180
            if (smoke or budget_stop or step == final_step or step % cfg['eval_steps'] == 0
                    or ('switch' in job and step % 50 == 0)
                    or (regime == 'g_then_m' and step == 3 * end // 4)):
                scores = evaluate()
                if not smoke:
                    save(i + len(group), scores)
                report('dev', dev=scores)
            if budget_stop:
                break
        state = 'completed' if step == final_step else 'budget_stop'
        report(state, final_step=final_step, examples=examples)
        write(out / 'completion.json', {'state': state, 'step': step, 'examples': examples})


def gpu_available():
    line = subprocess.check_output([
        'nvidia-smi', '-i', '0', '--query-gpu=memory.used,utilization.gpu',
        '--format=csv,noheader,nounits',
    ], text=True).strip()
    memory, utilization = map(int, line.split(','))
    return memory < 12_000 and utilization < 30


def probe_trial(job, trial, deadline):
    result_dir = ROOT / 'dev_probes'
    result_dir.mkdir(exist_ok=True)
    reference = job['origin']
    selected = read(trial / 'best.json')
    if 'switch' in job:
        end = job['end']
        checkpoints = [
            (job['name'], trial, checkpoint_path(trial, end)),
            (reference.parent.parent.name + f'_g{end}', reference, checkpoint_path(reference, end)),
            (reference.parent.parent.name + f"_g{job['switch']}", reference, checkpoint_path(reference, job['switch'])),
        ]
    else:
        checkpoints = [(job['name'], trial, Path(selected['path'])),
                       (reference.parent.parent.name + '_' + reference.name, reference,
                        Path(read(reference / 'best.json')['path']))]
    failures = []
    for key, run, cp in checkpoints:
        target = result_dir / f'{key}.json'
        if target.exists():
            continue
        remaining = deadline - time.time()
        if remaining < 600:
            return 'skipped_budget'
        with (result_dir / f'{key}.log').open('a') as log:
            try:
                run_probe = subprocess.run([sys.executable, '-u', str(ROOT / 'dev_probe.py'),
                                            str(run), str(cp), str(target)],
                                           stdout=log, stderr=subprocess.STDOUT,
                                           timeout=min(480, remaining - 60))
            except subprocess.TimeoutExpired:
                failures.append(key)
                continue
        if run_probe.returncode or not target.exists():
            failures.append(key)
    return failures if failures else 'completed'


def queue(hours):
    lock = (ROOT / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    deadline = time.time() + hours * 3600
    rows = []

    def status(state, active=None):
        write(ROOT / 'queue_status.json', dict(state=state, active=active, history=rows,
                                              deadline_unix=deadline, pid=os.getpid()))

    status('preflight')
    data, _ = verified_inputs()
    check_alignment(data)
    for job in JOBS:
        available = (deadline - time.time()) / 3600
        if available < job.get('min_hours', 0.15):
            rows.append(dict(job=job['name'], state='skipped_budget'))
            continue
        while time.time() < deadline - 540 and not gpu_available():
            status('waiting_for_gpu', job['name'])
            time.sleep(60)
        if (deadline - time.time()) / 3600 < job.get('min_hours', 0.15):
            rows.append(dict(job=job['name'], state='skipped_budget'))
            continue
        status('running', job['name'])
        with (ROOT / f"{job['name']}.log").open('x') as log:
            try:
                result = subprocess.run([sys.executable, '-u', __file__, '--job', job['name'],
                                         '--deadline', str(deadline)], stdout=log, stderr=subprocess.STDOUT,
                                        timeout=max(1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                rows.append(dict(job=job['name'], state='deadline'))
                break
        trial = ROOT / 'trials' / job['name'] / 'completion.json'
        outcome = read(trial) if trial.exists() else {'state': 'failed'}
        rows.append(dict(job=job['name'], returncode=result.returncode, **outcome))
        if result.returncode == 0 and outcome['state'] == 'completed':
            status('probing_dev', job['name'])
            rows[-1]['dev_probe'] = probe_trial(job, trial.parent, deadline)
    status('finished')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--preflight', action='store_true')
    actions.add_argument('--queue', type=float, metavar='HOURS')
    actions.add_argument('--job', choices=[job['name'] for job in JOBS])
    parser.add_argument('--deadline', type=float, default=float('inf'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.preflight:
        data, _ = verified_inputs()
        check_alignment(data)
        print('Verified shared schedule, paired training/dev rows, cache and curriculum checkpoints.')
    elif args.queue:
        if not 0 < args.queue <= 48:
            parser.error('queue must be between 0 and 48 hours')
        queue(args.queue)
    else:
        train(next(job for job in JOBS if job['name'] == args.job), args.deadline, args.smoke)


if __name__ == '__main__':
    main()

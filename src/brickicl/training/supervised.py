"""Paired Full-G/M-only training, regularization and supervision schedules."""
import json
import hashlib
import math
import os
import random
import time
from pathlib import Path

from brickicl.training.data import Corpus
from brickicl.posttrain.data import CompletionCollator
from brickicl.posttrain.bricknet_runtime import completion_loss

TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']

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

def verified_inputs(cfg):
    data = {key: Path(value) for key, value in cfg['data'].items()}
    for root in data.values():
        ready = read(root / 'READY.json')
        if ready.get('cross_split_overlap') != 0:
            raise ValueError(f'Training/development split overlap in {root}')
        for name, expected in ready['artifact_sha256'].items():
            if not Path(name).name.startswith('test.') and file_hash(root / name) != expected:
                raise ValueError(f'Cache checksum mismatch: {root / name}')
    check_alignment(data)
    return data, Path(cfg['schedule'])


def load_model(cfg):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(cfg['model'], torch_dtype=torch.bfloat16,
        device_map={'': 'cuda'}, attn_implementation='sdpa')
    for adapter in cfg['initial_adapters']:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False).merge_and_unload()
    torch.manual_seed(cfg['seed'])
    lora = cfg['lora']
    model = get_peft_model(model, LoraConfig(r=lora['rank'], lora_alpha=lora['alpha'],
        lora_dropout=lora['dropout'], task_type='CAUSAL_LM', target_modules=TARGETS))
    model.config.use_cache = False
    if cfg['gradient_checkpointing']:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
    return model, AutoTokenizer.from_pretrained(cfg['model'])


def train(cfg, resume=False):
    import numpy as np
    import torch
    from transformers import get_cosine_schedule_with_warmup


    job = {'name': cfg['name'], 'weight_g': cfg['weight_g'], 'end': cfg.get('max_steps'), 'regime': cfg.get('regime')}
    if job['end'] is None: job.pop('end')
    w = job['weight_g']
    weights = {'M': 1.0 - w, 'G': w}
    regime = job.get('regime')
    if regime not in (None, 'mixed_3g_1m', 'g_then_m'):
        raise ValueError(f'Unknown curriculum: {regime}')
    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    if not resume and (out/'latest.json').exists():
        raise ValueError('An existing checkpoint is present; pass --resume or choose another output')
    config_record = cfg
    if (out / 'config.json').exists():
        if read(out / 'config.json') != config_record:
            raise ValueError(f'Checkpoint configuration changed in {out}')
    else:
        write(out / 'config.json', config_record)
    data, schedule = verified_inputs(cfg)
    batches = load_rows(schedule)
    dev_refs = read(Path(cfg['dev_selection']))
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(2)
    if cfg.get('initialization') == 'RAW_QWEN3':
        torch.backends.cuda.matmul.allow_tf32 = True
    model, tokenizer = load_model(cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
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
    final_step = job.get('end', total_steps)
    if not 0 < final_step <= total_steps:
        raise ValueError(f'The step limit must be between 1 and {total_steps}')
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
            if (step == final_step or step % cfg['eval_steps'] == 0
                    or (regime == 'g_then_m' and step == 3 * end // 4)):
                scores = evaluate()
                save(i + len(group), scores)
                report('dev', dev=scores)
        state = 'completed'
        report(state, final_step=final_step, examples=examples)
        write(out / 'completion.json', {'state': state, 'step': step, 'examples': examples})

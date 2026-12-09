"""Repack historical records and new evaluations into the two-mode Viewer."""

import argparse
import hashlib
import importlib.util
import json
import lzma
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from bricknet import graph_to_ldr, parse_sample, tree_to_graph
from brickicl.sampling.build import read_graphs
from brickicl.viz.lazy_catalog import _write_json, write_catalog


LABELS = {
    'frozen_official': 'Bricknet (0.6B)',
    'post_pt': 'Bricknet + ourdata + M_only',
    'fullg_pt': 'Bricknet + ourdata + Full_G',
    'masked': 'Bricknet + Bricknet_traindata_aug + Full_G',
    'plain': 'Bricknet + Bricknet_traindata + Full_G',
    'direct_m': 'Qwen + ourdata + M_only',
    'direct_g': 'Qwen + ourdata + Full_G',
    'qwen_official': 'Qwen + 官方 paths 抽样70k + Full_G',
    'qwen_order_plain': 'Qwen3 直接 PT · 对照 · 2211',
    'qwen_order_masked': 'Qwen3 直接 PT · 增强 · 2211',
    'qwen_regularized_1500': 'Qwen + ourdata + Full_G + AdamW 0.05',
    'qwen_regularized_1000': 'Full-G 正则化 · WD0.10 / dropout0.15 · 1000',
    'grpo_pt': 'Bricknet + Bricknet_traindata_aug + Full_G + GRPO',
}
CASES = '测试数据（100 个固定案例）'
SLA = 'nzd 重采样数据（v2）'
GRPO = '强化学习数据（GRPO）'


def read(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def placement_lines(path):
    return [line for line in path.splitlines() if line.startswith('1 ')]


class Viewer:
    def __init__(self, project, directory, captions):
        self.models = directory / 'models'
        self.models.mkdir(parents=True, exist_ok=True)
        spec = importlib.util.spec_from_file_location('viewer_pack', project/'baseline/repro/viewer/pack.py')
        self.packer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.packer)
        self.library = self.packer.build_index()
        self.captions = captions
        self.rows = []
        self.hidden = {}
        self.missing = []

    def add(self, file, path, task, group, title, *, hidden=False, geometry=None, replace=False, **fields):
        text = path.rstrip('\n') + '\n' if path else ''
        parsed = parse_sample(text) if text else None
        if geometry is None:
            geometry = graph_to_ldr(tree_to_graph(parsed.tree)) if parsed and parsed.tree.parts else ''
        parts = placement_lines(geometry)
        if not parts:
            self.missing.append({'file': file, 'reason': 'original sample has no valid parts'})
        mpd, absent = self.packer.embed(parts, self.library)
        if absent:
            raise RuntimeError(f'{file}: {absent}')
        output = self.models / file
        output.parent.mkdir(parents=True, exist_ok=True)
        if replace or not output.exists():
            pending = output.with_suffix('.pending')
            pending.write_text(mpd, encoding='utf-8')
            pending.replace(output)
        row = dict(file=file, task=task, group=group, title=title, path=text,
                   caption='', n_parts=len(parts), parse_error=parsed.error if parsed else None, collisions=[])
        row.update(fields)
        if hidden:
            name = 'meta/' + hashlib.sha256(file.encode()).hexdigest()[:20] + '.json'
            _write_json(self.models / name, row)
            self.hidden[file] = dict(file=file, meta=name, task=task, group=group, title=title)
        else:
            self.rows.append(row)
        return row

    def publish(self):
        assert len({r['file'] for r in self.rows}) == len(self.rows)
        _write_json(self.models/'manifest.json', self.rows)
        write_catalog(self.models, self.rows)
        catalog = json.loads((self.models/'catalog.json').read_text())
        catalog['hidden_entries'] = self.hidden
        _write_json(self.models/'catalog.json', catalog)
        counts = Counter(g['task'] for g in catalog['groups'])
        print('viewer groups:', dict(counts), flush=True)
        return {'groups':dict(counts), 'entries':len(self.rows), 'hidden':len(self.hidden), 'notes':self.missing}


def source_number(row):
    return int(row['source_key'].split(':')[-1])


def pack_eval(viewer, project, inputs, previous):
    originals = [r for r in inputs if r['origin'] == 'legacy_official_val_reordered_DFS']
    assert len(originals) == 36 and len({source_number(r) for r in originals}) == 18
    for row in inputs:
        sid = source_number(row)
        condition = row['condition']
        label = '原始' if condition == 'original' else '加长'
        main = row['prefix']
        for name, text in [('input', main), ('reference', main+row['target_'+row['expected']])]:
            viewer.add(f'eval100_official_dfs_20261122/data/{sid}_{condition}_{name}.mpd',
                       text, 'posttrain_icl', CASES, f'#{sid} · {label} · '+('输入' if name=='input' else '目标参考'),
                       hidden=name=='input', is_input=name=='input', is_reference=name=='reference',
                       source=sid, condition=condition, heldout_from=row['n_prefix'],
                       caption=viewer.captions[sid], provenance='original_evaluation_input')
    print('packed 100 paired evaluation works',flush=True)
    for key,label in LABELS.items():
        path = project/f'runs/restored_paper_eval/{key}_dfs_64/results/{key}'
        assert (path/'VERIFIED.json').is_file()
        scored = {r['id']:r for r in read(path/'p1.scored.jsonl')}
        for row in originals:
            sid = source_number(row)
            condition = row['condition']
            cn = '原始' if condition == 'original' else '加长'
            samples = scored[row['id']]['samples']
            assert len(samples) == 4
            for i,sample in enumerate(samples):
                viewer.add(f'replayed_completion/{key}/{sid}/{condition}_s{i+1}.mpd',
                           row['prefix']+sample['text'], 'completion_given_head', label,
                           f'#{sid} · {cn} · 样本 {i+1}/4', source=sid, arm=key, prime=1,
                           heldout_from=row['n_prefix'], condition=condition, sample_index=i,
                           collisions=sample['collisions'], caption=viewer.captions[sid],
                           evaluation_metrics={k: sample[k] for k in ('pose_f1','node_f1','parse_ok','exact')},
                           provenance='new_inference_on_restored_checkpoint', note='新容器重新推理，沿用18件历史测试作品。')
        for mode,filename,cn in [('natural','free.scored.jsonl','允许 EOS'),
                                 ('no_eos','free_no_eos.scored.jsonl','禁止 EOS')]:
            samples = read(path/filename)
            assert len(samples)==64
            for i,sample in enumerate(samples[:4]):
                viewer.add(f'replayed_free/{key}/{mode}_s{i+1}.mpd', sample['text'], 'from_scratch',
                           'PT · '+label, f'{cn} · 样本 {i+1}/4', arm=key, from_scratch=True,
                           heldout_from=0, sample_index=i, eos_condition=mode, collisions=sample['collisions'],
                           evaluation_metrics={k:sample[k] for k in ('valid_length','collision_free_length')},
                           provenance='new_inference_on_restored_checkpoint')
        print('packed replayed results', key, flush=True)

    old = previous/'work/previous/from_scratch06'
    full = previous/'work/current/fullg_main_eval06/generation_eval/SFT.jsonl'
    for key,label,source in [
        ('frozen_sft','BrickNet 0.6B SFT',old/'frozen_sft.jsonl'),
        ('post_sft','BrickNet + ourdata + M_only（SFT）',old/'post_sft.jsonl'),
        ('fullg_sft','BrickNet + ourdata + Full_G（SFT）',full),
    ]:
        rows = read(source)
        for i,sample in enumerate(rows[:4]):
            viewer.add(f'archived_free/{key}/natural_s{i+1}.mpd',sample['text'], 'from_scratch',
                       'SFT · '+label, f'样本 {i+1}/4', caption=sample.get('prompt',''),
                       arm=key, from_scratch=True, heldout_from=0, sample_index=i,
                       collisions=sample.get('collisions'), provenance='historical_saved_generation')


def pack_training_examples(viewer, project, location):
    sla = project/'runs/restored_sla_20261201/sft_train_v2'
    plain = read(sla/'plain.jsonl')
    seen = set()
    for i, row in enumerate(read(sla/'masked.jsonl')):
        if row['source'] in seen or not (30 <= row['nodes'] <= 80 and 3 <= row['k'] <= 12 and row['jump']):
            continue
        seen.add(row['source'])
        assert plain[i]['source']==row['source'] and sorted(plain[i]['order'])==sorted(row['order'])
        prefix = ''.join(row['path'].splitlines(keepends=True)[:2*row['n_prefix']-1])
        for typ, text, cutoff in [('plain',plain[i]['path'],row['nodes']),('prefix',prefix,row['n_prefix']),
                                  ('masked',row['path'],row['n_prefix'])]:
            viewer.add(f'viewer_shared_20261121/data/nzd_v2/row{i}_{typ}.mpd', text, 'posttrain_icl', SLA,
                       f'sft:{row["source"]} · '+{'plain':'普通 DFS','prefix':'增强输入','masked':'M 置后'}[typ],
                       heldout_from=cutoff, provenance='reconstructed_original_sla_pool')
        if len(seen)==4:
            break
    seen.clear()
    for i,row in enumerate(read(project/'runs/restored_grpo_v21/dev/test.jsonl')):
        if row['source'] in seen or not (3 <= row['k'] <= 10 and row['jump']):
            continue
        seen.add(row['source'])
        for kind,text in [('input',row['prefix']),('target',row['prefix']+row['target'])]:
            viewer.add(f'viewer_shared_20261121/data/grpo/dev{i}_{kind}.mpd', text, 'posttrain_icl', GRPO,
                       f'sft:{row["source"]} · '+('提示' if kind=='input' else '目标'),
                       heldout_from=row['n_prefix'], provenance='reconstructed_original_grpo_development_pool')
        if len(seen)==4:
            break
    info = read_legacy(location/'legacy_review.json')
    ready = project/'runs/restored_paper_rma_20261201/runs/structural_20261114'
    data = Path(os.environ['BRICKNET_DATA'])/'dataset'
    graphs = read_graphs(data/'sft.npz.xz')
    for version in ('v2','v3'):
        cases = [row for row in info if row.get('name') and row['version']==version]
        targeted = {row['id'] for row in cases}
        records = {}
        with (ready/f'sft/{version}_train.jsonl').open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['id'] in targeted:
                    records[row['id']] = row
        for meta in cases:
            sid = meta['source']
            original = graph_to_ldr(graphs[sid])
            allowed = len(placement_lines(original)) == meta['before_parts']
            if allowed:
                viewer.add(meta['before'], '', 'posttrain_icl', '官方原作', f'{meta["name"]} · {meta["source_key"]}',
                           geometry=original, caption=meta['caption'], is_reference=True,
                           provenance='official_graph_with_matching_source_and_part_count')
            else:
                viewer.missing.append({'file':meta['before'],'reason':'official source and archived part count differ'})
            row = records.get(meta['id'])
            if row is None or row['selected_parts']!=meta['after_parts']:
                viewer.missing.append({'file':meta['after'],'reason':'exact archived augmented record unavailable'})
                continue
            group = f'结构修改训练数据（{version}）'
            viewer.add(meta['after'],row['prompt']+row['completion'],'posttrain_icl',group,
                       f'{meta["name"]} · {meta["source_key"]} · 参考', caption=meta['description'],
                       heldout_from=row['n_prefix'], evidence_positions=row['evidence_positions'],
                       is_reference=True, provenance='archived_augmentation_record_id')
    print('packed available archived training examples', flush=True)


def read_legacy(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def pack_archived_sft(viewer, previous):
    original = previous/'work/previous/posttrain_eval06'
    full = previous/'work/current/fullg_main_eval06'
    for arm, group, root in [
        ('frozen_sft','BrickNet 0.6B SFT',original),
        ('post_sft','BrickNet + ourdata + M_only（SFT）',original),
        ('fullg_sft','BrickNet + ourdata + Full_G（SFT）',full),
    ]:
        inputs={r['id']:r for r in read(root/'legacy_triads.jsonl')}
        outputs=[r for r in read(root/f'legacy.{arm}.jsonl') if r['condition'] in ('original','stretched')]
        assert len(outputs)==36 and len({r['source_key'] for r in outputs})==18
        outputs.sort(key=lambda r:(source_number(r)!=114,source_number(r),r['condition']))
        for result in outputs:
            row=inputs[result['id']]
            sid=source_number(row)
            cond=row['condition']
            assert row['prime']==result['prime']==1 and row['n_prefix']==result['n_prefix']
            declared=result.get('same_path_prefix_sha256')
            if declared:
                assert hashlib.sha256(row['prefix'].encode()).hexdigest()==declared
            assert len(result['samples'])==4
            for i,sample in enumerate(result['samples']):
                viewer.add(f'archived_completion/{arm}/{sid}/{cond}_s{i+1}.mpd',
                           row['prefix']+sample['text'],'completion_given_head',group,
                           f'#{sid} · '+('原始' if cond=='original' else '加长')+f' · 样本 {i+1}/4',
                           heldout_from=row['n_prefix'], prime=1, source=sid, condition=cond, arm=arm,
                           collisions=sample['collisions'], caption=viewer.captions[sid],
                           evaluation_metrics={k:sample[k] for k in ('pose_f1','node_f1','parse_ok','exact')},
                           provenance='historical_saved_generation',
                           note='旧实验保存的首块提示和生成记录。')
        print('packed archived completion results',arm,flush=True)


def pack_rollback(viewer, previous):
    saved=previous/'work/previous/posttrain_eval06/legacy_triads.jsonl'
    original = {r['id']:r for r in read(saved)}
    for arm,key in [('frozen_pt','frozen_official'),('post_pt','post_pt'),('fullg_pt','fullg_pt')]:
        for row in read(previous/f'outputs/PT-rollback/{arm}.jsonl'):
            case = original[row['id']]
            i = row['sample_index']
            sid = source_number(case)
            for kind in ('sample','baseline'):
                sample = row[kind]
                text = sample['text']
                assert row['prefix_parts']==case['n_prefix'] and case['prime']==1
                text = case['prefix'] + text if not text.startswith('a ') else text
                entry = viewer.add(f'rollback_pt/{sid}/{arm}_{kind}_s{i+1}.mpd', text, 'rollback_pt', LABELS[key],
                                   f'#{sid} · '+('回退' if kind=='sample' else '普通采样')+f' · 样本 {i+1}',
                                   replace=True, heldout_from=row['prefix_parts'], arm=arm, sample_index=i, source=sid,
                                   caption=viewer.captions[sid], collisions=sample['collisions'],
                                   provenance='historical_saved_rollback_records')
                assert entry['n_parts']==row['prefix_parts']+sample['n_generated'], (row['id'],kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('location',type=Path)
    parser.add_argument('output',type=Path)
    append = parser.add_mutually_exclusive_group()
    append.add_argument('--append-archived-sft', action='store_true')
    append.add_argument('--append-archived-rollback', action='store_true')
    args = parser.parse_args()
    project = Path(os.environ['BRICKICL_PROJECT'])
    recovery = Path(os.environ['BRICKICL_RECOVERY'])
    previous = recovery/'historical/previous'
    captions_path = Path(os.environ['BRICKNET_DATA'])/'dataset/captions_val.jsonl.xz'
    with lzma.open(captions_path,'rt',encoding='utf-8') as stream:
        captions = [json.loads(line)['caption'] for line in stream]
    args.output.mkdir(parents=True, exist_ok=True)
    for filename in ('index.html','paper.html'):
        shutil.copyfile(args.location/filename,args.output/filename)
    library = args.output/'ldraw'
    if not library.exists():
        library.symlink_to(Path(os.environ['BRICKNET_DATA'])/'ldraw',target_is_directory=True)
    viewer = Viewer(project,args.output,captions)
    if args.append_archived_sft or args.append_archived_rollback:
        previous_status=json.loads((args.output/'RESTORATION.json').read_text())
        viewer.missing=previous_status['notes']
        manifest=json.loads((viewer.models/'manifest.json').read_text())
        prefix='archived_completion/' if args.append_archived_sft else 'rollback_pt/'
        viewer.rows=[r for r in manifest if not r['file'].startswith(prefix)]
        cat=json.loads((viewer.models/'catalog.json').read_text())
        viewer.hidden=cat.get('hidden_entries',{})
        if args.append_archived_sft:
            pack_archived_sft(viewer,previous)
        else:
            viewer.missing=[r for r in viewer.missing if r['reason']!='archived rollback prefix differs from current test prefix']
            pack_rollback(viewer,previous)
        _write_json(args.output/'RESTORATION.json', viewer.publish())
        return
    inputs = read(previous/'evaluation/p1_inputs.jsonl')
    assert len(inputs)==200
    pack_eval(viewer,project,inputs,previous)
    pack_archived_sft(viewer,previous)
    pack_rollback(viewer,previous)
    pack_training_examples(viewer,project,args.location)
    _write_json(args.output/'RESTORATION.json', viewer.publish())


if __name__=='__main__':
    main()

"""Restore matched two-copy references and repack available predictions."""

import argparse
import importlib.util
import json
import lzma
import os
from pathlib import Path

from brickicl.viz import pack_probe
from brickicl.viz.lazy_catalog import _write_json


def read(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('viewer', type=Path)
    parser.add_argument('--results', nargs='*', type=Path, default=[])
    args = parser.parse_args()
    project = Path(os.environ['BRICKICL_PROJECT'])
    src = project/'baseline/repro/viewer/pack.py'
    spec = importlib.util.spec_from_file_location('viewer_pack', src)
    original_pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original_pack)
    pack_probe.VIEWER = args.viewer
    pack_probe.viewer_pack = lambda: original_pack
    pack = pack_probe.Packer()
    models=args.viewer/'models'
    catalog=json.loads((models/'catalog.json').read_text())
    with lzma.open(Path(os.environ['BRICKNET_DATA'])/'dataset/captions_val.jsonl.xz','rt',encoding='utf-8') as f:
        captions=[json.loads(line)['caption'] for line in f]
    inputs={ (r['pair'],r['condition']):r for r in read(args.inputs) if r['condition'] in ('original','stretched') }
    assert len(inputs)==36
    for r in inputs.values():
        sid,cond=r['source'],r['condition']
        assert r['demo_text']==r['query_prefix']+r['target_'+r['expected']]
        pack.add_pair(f'matched_{sid}_{cond}_reference.mpd',r['demo_text'],r['demo_text'],r['n_prefix'],
                      title='原样 · 完整答案' if cond=='original' else '加长 · 完整答案',
                      group=f'同构双模型 r=4 · #{sid}', caption=pack_probe.first_sentence(captions[sid]),
                      is_reference=True, source=sid, condition=cond,
                      provenance='historical_recipe_and_official_source')
    for file in args.results:
        for result in read(file):
            if result['condition'] not in ('original','stretched'):
                continue
            r=inputs[result['pair'],result['condition']]
            sid,cond=r['source'],r['condition']
            size=result['model'].split('-')[-1]
            assert len(result['samples'])==8
            for i, sample in enumerate(result['samples'],1):
                pack.add_pair(f'matched_{sid}_{cond}_{size}_sample{i}.mpd', r['demo_text'],
                              r['query_prefix']+sample['raw_completion'],r['n_prefix'],
                              title=f'{size} · 样本 {i}', group=f'同构双模型 r=4 · #{sid}',
                              caption=pack_probe.first_sentence(captions[sid]), source=sid, condition=cond,
                              provenance='new_inference_using_original_recipe')
    pack.save()
    current=json.loads((models/'catalog.json').read_text())
    for k in ('hidden_entries','aliases'):
        if k in catalog:
            current[k]=catalog[k]
    _write_json(models/'catalog.json',current)


if __name__=='__main__':
    main()

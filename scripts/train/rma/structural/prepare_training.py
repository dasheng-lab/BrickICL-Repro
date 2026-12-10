"""Create a shared length-grouped schedule and development subset for paired M/G caches."""
import json
import os
from pathlib import Path


def main():
    import torch
    from transformers.trainer_pt_utils import LengthGroupedSampler
    root = Path(os.environ.get('BRICKICL_RMA_ROOT', 'data/rma')).resolve()
    for mode in ['PT', 'SFT']:
        rows = {scope: {pool: [json.loads(line) for line in
                (root/f'cache/{mode}_{scope}'/pool/'train.index.jsonl').read_text().splitlines()]
                for pool in ['v2','v3']} for scope in ['M','G']}
        refs, lengths = [], []
        for pool in ['v2','v3']:
            if [r['id'] for r in rows['M'][pool]] != [r['id'] for r in rows['G'][pool]]:
                raise ValueError('M-only and Full-G caches must use the same assembly ordering')
            for index, item in enumerate(rows['M'][pool]):
                refs.append({'dataset':pool,'row_index':index})
                lengths.append(max(item['length'], rows['G'][pool][index]['length']))
        if len(refs) != 70000:
            raise ValueError(f'The paper schedule requires 70,000 examples, received {len(refs)}')
        sampler = LengthGroupedSampler(batch_size=4, lengths=lengths,
            generator=torch.Generator().manual_seed(0))
        order = list(sampler)
        batches = [[refs[k] for k in order[start:start+4]] for start in range(0,len(order),4)]
        (root/f'{mode}_schedule.jsonl').write_text(''.join(json.dumps(b)+'\n' for b in batches))
        development = []
        for pool in ['v2','v3']:
            indices = {scope: [json.loads(line) for line in
                (root/f'cache/{mode}_{scope}'/pool/'dev.index.jsonl').read_text().splitlines()]
                for scope in ['M','G']}
            if [r['id'] for r in indices['M']] != [r['id'] for r in indices['G']] or not indices['M']:
                raise ValueError('Paired development examples are missing or misaligned')
            chosen = torch.randperm(len(indices['M']), generator=torch.Generator().manual_seed(0)).tolist()[:128]
            development += [{'dataset':pool,'row_index':i} for i in chosen]
        (root/f'{mode}_dev_selection.json').write_text(json.dumps(development, indent=2)+'\n')
        print(f'{mode}: {len(refs)} training examples, {len(development)} development examples')


if __name__ == '__main__':
    main()

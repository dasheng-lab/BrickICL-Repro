from common import *
import sys,subprocess
from collections import Counter
import numpy as np
sys.path.insert(0,str(P))
from bricknet import parse_sample
def summary(values):
    hist=Counter(values);n=sum(hist.values());return {'n':n,'min':min(hist),'max':max(hist),'mean':sum(k*v for k,v in hist.items())/n,'hist':dict(sorted(hist.items()))}
official=OLD/'official_source/scripts/train/qwen/baseline/official_selected.jsonl'
cache=P/'runs/restored_paper_rma_20261201/runs/structural_20261114/cache/PT_G'
train=summary(sum(' | ' in line for line in r['path'].splitlines()) for r in rows(official))
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(P/'models/Qwen3-0.6B',local_files_only=True)
marker=tok.encode(' |',add_special_tokens=False)
assert len(marker)==1 and tok.decode(marker)==' |'
rma={}
for pool in ['v2','v3']:
    index=rows(cache/pool/'train.index.jsonl');tokens=np.memmap(cache/pool/'train.u32',dtype=np.uint32,mode='r');counts=[]
    for i,r in enumerate(index):
        part=tokens[r['offset']:r['offset']+r['length']];count=int(np.count_nonzero(part==marker[0]));counts.append(count)
        if i%1000==0:
            text=tok.decode(part.tolist(),skip_special_tokens=True);parsed=parse_sample(text)
            assert parsed.error is None and len(parsed.tree.parts)==count
    rma[pool]=summary(counts)
test={'original':[],'stretched':[]}
for row in rows(OLD/'verified_p1_inputs.jsonl'):
    parsed=parse_sample(row['prefix']+row['target_'+row['expected']]);assert not parsed.error
    n=len(parsed.tree.parts)-row['n_prefix']+row['prime'];test[row['condition']].append(n)
assert len(test['original'])==len(test['stretched'])==100
assert all(b-a==4 for a,b in zip(test['original'],test['stretched']))
stats={'official_training':train,'rma_by_pool':rma,'test_by_condition':{c:summary(v) for c,v in test.items()},
       'test_length_definition':'Full target module including the supplied first target brick; completion scoring excludes that supplied brick.'}
stats['rma_length_definition']='Actual serialized Full-G training sequences decoded from train.u32, not the selected_parts metadata field.'
assert train['n']==70000 and sum(r['n'] for r in rma.values())==70000
save(ROOT/'report/length_stats.json',stats)
subprocess.run([str(P/'.conda/bin/python'),str(ROOT/'plot_length_distributions.py'),'--stats',str(ROOT/'report/length_stats.json'),'--out',str(ROOT/'report/fig/data_length_distributions.pdf')],check=True)
print({c:summary(v)['mean'] for c,v in test.items()})

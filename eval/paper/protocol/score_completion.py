from common import *
import argparse,sys
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path[:0]=[str(P),str(OLD)]
from bricknet import parse_sample,tree_to_graph,decode_graph
from brickicl.eval.match import same_pose
from score_success4 import score_one,prefix_text

def main():
    ap=argparse.ArgumentParser();ap.add_argument('arm');ap.add_argument('order');a=ap.parse_args()
    job=next(j for j in read(ROOT/'manifest.json')['groups'] if j['arm']==a.arm and j['order']==a.order)
    out=ROOT/'completion'/a.order/a.arm
    if (out/'COMPLETE.json').exists():return
    inputs={r['id']:r for r in rows(job['inputs'])};sources=sorted({r['source_key'] for r in inputs.values()})
    refs={}
    for key,r in inputs.items():
        p=parse_sample(r['prefix']+r['target_'+r['expected']]);assert p.error is None
        cut=r['n_prefix'];refs[key]=(p.tree.parts[cut:],decode_graph(tree_to_graph(p.tree))[cut:])
    perwork=[];perseed={};matrices={c:{'f1':[],'success':[]} for c in ['original','stretched']}
    for seed in SEEDS:
        scored={}
        for row in rows(Path(job['raw'])/f'seed-{seed}.jsonl'):
            inp=inputs[row['id']];assert row['prefix_sha256']==inp['prefix_sha256']
            cut=inp['n_prefix'];target,mats=refs[row['id']];n=len(target);sample_scores=[]
            for sample in row['samples']:
                full=inp['prefix']+sample['text'];first=prefix_text(full,cut+n)
                parsed=parse_sample(first if first is not None else full)
                parts=parsed.tree.parts[cut:cut+n];poses=decode_graph(tree_to_graph(parsed.tree))[cut:cut+n]
                ok=np.zeros((len(parts),n),dtype=np.int8)
                for i,p in enumerate(parts):
                    for j,q in enumerate(target):
                        if p.part_id==q.part_id and same_pose(p.part_id,poses[i],mats[j]):ok[i,j]=1
                matches=int(ok[linear_sum_assignment(-ok)].sum()) if ok.size else 0
                success=score_one(inp,sample['text'])
                sample_scores.append({'pose_f1':2*matches/(len(parts)+n),'n_scored':len(parts),**success})
            f1=float(np.mean([s['pose_f1'] for s in sample_scores]));s4=any(s['success'] for s in sample_scores)
            scored[(row['source_key'],row['condition'])]=(f1,s4)
            perwork.append({'id':row['id'],'source_key':row['source_key'],'condition':row['condition'],'seed':seed,'pose_f1':f1,'success_at_4':s4,'samples':sample_scores})
        perseed[str(seed)]={}
        for c in matrices:
            f=[scored[(s,c)][0] for s in sources];su=[100*scored[(s,c)][1] for s in sources]
            matrices[c]['f1'].append(f);matrices[c]['success'].append(su)
            perseed[str(seed)][c]={'pose_f1':float(np.mean(f)),'success_at_4_percent':float(np.mean(su))}
    draws=np.random.default_rng(20261205).integers(0,100,(10000,100))
    summary={'arm':a.arm,'order':a.order,'input_sha256':job['input_sha256'],'weights':job['adapters'],
       'metric_version':VERSION,'works':100,'samples':2400,'seeds':SEEDS,'per_seed':perseed,'pose_f1':{},'success_at_4_percent':{},'ci95':{}}
    for c in matrices:
        summary['ci95'][c]={}
        for short,key in [('f1','pose_f1'),('success','success_at_4_percent')]:
            mean=np.asarray(matrices[c][short]).mean(0)
            summary[key][c]=float(mean.mean());summary['ci95'][c][key]=np.quantile(mean[draws].mean(1),[.025,.975]).tolist()
    save_rows(out/'per-work.jsonl',perwork);save(out/'metrics.json',summary);save(out/'COMPLETE.json',{'verified_samples':2400})
    print(a.arm,a.order,summary['pose_f1'],summary['success_at_4_percent'],flush=True)
if __name__=='__main__':main()

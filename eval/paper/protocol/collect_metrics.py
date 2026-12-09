from common import *
import argparse,csv,time
import numpy as np

def collect():
    manifest=read(ROOT/'manifest.json');metadata=read(ROOT/'display_metadata.json');result=[];pending=[]
    draws=np.random.default_rng(20261205).integers(0,100,(10000,100))
    for job in manifest['groups']:
        arm,order=job['arm'],job['order'];folder=ROOT/'completion'/order/arm
        cp=folder/'metrics.json';dp=folder/'teacher_forced_dlo.csv';gp=ROOT/'generation'/job['generation_arm']/'metrics.json'
        missing=[name for name,path in [('completion',cp),('log_odds',dp),('generation',gp)] if not path.exists()]
        row={'arm':arm,'label':metadata['labels'].get(arm,arm),'order':order,'checkpoint':list(job['adapters'])[-1],
          'weights_rebuilt':job['custom_weights_retrained'],'input_sha256':job['input_sha256'],'generation_arm':job['generation_arm'],
          'state':'complete' if not missing else 'pending','missing':missing}
        if cp.exists():
            c=read(cp);row.update({'pose_f1':c['pose_f1'],'success_at_4_percent':c['success_at_4_percent'],'completion_ci95':c['ci95'],'completion_per_seed':c['per_seed'],'completion_samples':c['samples']})
        if dp.exists():
            with dp.open() as f:d=list(csv.DictReader(f))
            assert len(d)==200
            by={}
            for r in d:by.setdefault(r['source'],{})[r['condition']]=float(r['log_odds'])
            assert len(by)==100 and all(len(v)==2 for v in by.values())
            sources=sorted(by);vals=np.array([by[k]['stretched']-by[k]['original'] for k in sources])
            row['delta_log_odds']=float(vals.mean());row['delta_ci95']=np.quantile(vals[draws].mean(1),[.025,.975]).tolist()
            row['log_odds']={cond:float(np.mean([by[k][cond] for k in sources])) for cond in ['original','stretched']}
            row['positive_delta_works']=int(sum(vals>0))
        if gp.exists():row['generation']=read(gp)['metrics']
        result.append(row)
        if missing:pending.append({'arm':arm,'order':order,'missing':missing})
    save(ROOT/'all_results.json',result)
    flat=[]
    for r in result:
        f={k:r[k] for k in ['arm','label','order','checkpoint','state','weights_rebuilt']}
        for c in ['original','stretched']:
            for field in ['pose_f1','success_at_4_percent','log_odds']:f[field+'_'+c]=r.get(field,{}).get(c,'')
        f['delta_log_odds']=r.get('delta_log_odds','')
        for mode in ['natural','no_eos']:
            for field in ['valid_length','collision_free_length']:f[mode+'_'+field]=r.get('generation',{}).get(mode,{}).get(field,{}).get('mean','')
            f[mode+'_samples']=r.get('generation',{}).get(mode,{}).get('samples','')
            f[mode+'_collision_coverage']=r.get('generation',{}).get(mode,{}).get('collision_coverage','')
        flat.append(f)
    path=ROOT/'all_results.csv';tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    tmp.replace(path)
    statuses=[read(p) for p in (ROOT/'status').glob('*.json')]
    status={'expected_groups':43,'complete_groups':sum(r['state']=='complete' for r in result),
        'completion_scored_groups':sum('pose_f1'in r for r in result),'teacher_forced_groups':sum('delta_log_odds'in r for r in result),
        'generation_complete_models':len(list((ROOT/'generation').glob('*/COMPLETE.json'))),
        'expected_generation_models':manifest['unique_generation_weights'],'pending':pending,
        'failures':[r for r in statuses if r['state']=='failed'],'updated':time.time()}
    save(ROOT/'STATUS.json',status)
    print({k:v for k,v in status.items() if k not in ['pending','failures']},flush=True)
    return status
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');a=p.parse_args()
    while True:
        s=collect()
        if not a.watch or s['complete_groups']==43:break
        time.sleep(30)

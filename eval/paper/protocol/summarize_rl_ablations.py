from common import *
import argparse,sys,time,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path[:0]=[str(P),str(OLD)]
from score_success4 import score_one
R=ROOT/'rl_ablations';F=R/'fig';F.mkdir(exist_ok=True,parents=True)
def given_first(r):
    if r['k']<2:return None
    lines=r['target'].splitlines(keepends=True)
    return r|{'prefix':r['prefix']+''.join(lines[:2]),'target':''.join(lines[2:]),'n_prefix':r['n_prefix']+1,'k':r['k']-1}
def run():
    configs=[('lambda0',R/'lambda0',True),('lambda025',R/'lambda025',True),('lambda05',OLD/'grpo/full',True),
             ('lambda1',R/'lambda1',True),('early_f1',R/'early_f1',False),('early_f2',R/'early_f2',False)]
    original=rows(OLD/'grpo/dev/test.jsonl');data={};cache=R/'scored-dev';cache.mkdir(exist_ok=True)
    for name,folder,first in configs:
        source=[given_first(r) for r in original] if first else original;source={r['pair']:r for r in source if r}
        records=[]
        for path in sorted((folder/'dev').glob('step-*.jsonl'),key=lambda p:int(p.stem.split('-')[-1])):
            step=int(path.stem.split('-')[-1]);dest=cache/f'{name}-{step}.json'
            if dest.exists():s=read(dest)
            else:
                try:sample_rows=rows(path)
                except (ValueError,OSError):continue
                if len(sample_rows)!=len(source):continue
                f1=[];empties=[];collision=[];success=[]
                for r in sample_rows:
                    target=source[r['pair']];vals=r['samples'];assert len(vals)==4
                    f1.append(float(np.mean([s['f1'] for s in vals])))
                    empties.append(float(np.mean([s['n_generated']==0 for s in vals])))
                    # Current reward code stores geometric validity for every sample.
                    nonempty=[s for s in vals if s['n_generated']>0]
                    collision.extend(s.get('n_colliding_added',0)>0 for s in nonempty)
                    if first:
                        inp={'prefix':target['prefix'],'n_prefix':target['n_prefix'],'prime':1,'expected':'short','target_short':target['target']}
                        success.append(any(score_one(inp,s['text'])['success'] for s in vals))
                s={'step':step,'works':len(sample_rows),'f1':float(np.mean(f1)),'empty_rate':float(np.mean(empties)),
                   'collision_rate_nonempty':float(np.mean(collision)) if collision else 0,
                   'success_at_4_percent':100*float(np.mean(success)) if first else None,
                   'f1_per_prompt':f1,'source_order':[r['pair'] for r in sample_rows]}
                save(dest,s)
            records.append(s)
        data[name]=records
    save(R/'current-dev-results.json',data)
    fig,axes=plt.subplots(1,3,figsize=(11,3),layout='constrained')
    n=np.arange(0,11)
    for beta,label,color in [(1,'F1','#2768a5'),(2,'F2','#de862d')]:
        axes[0].plot(n,(1+beta**2)*np.minimum(n,5)/(beta**2*5+n),label=label,color=color)
    for name,label,color in [('early_f1','F1 reward','#2768a5'),('early_f2','F2 reward','#de862d')]:
        rec=data[name]
        if rec:
            axes[1].plot([r['step'] for r in rec],[r['f1'] for r in rec],label=label,color=color)
            axes[2].plot([r['step'] for r in rec],[r['empty_rate'] for r in rec],label=label,color=color)
    for ax,title in zip(axes,['Pose reward for target length 5','Development F1','Empty completion rate']):ax.set_title(title,fontsize=10);ax.grid(alpha=.2);ax.legend(fontsize=7)
    axes[0].set_xlabel('Generated bricks');axes[1].set_xlabel('GRPO update');axes[2].set_xlabel('GRPO update')
    fig.savefig(F/'grpo_f1_f2_rerun.pdf');fig.savefig(F/'grpo_f1_f2_rerun.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3),layout='constrained')
    baseline={r['step']:r for r in data['lambda0']}
    for name,label,color in [('lambda0','lambda=0','#79818c'),('lambda025','lambda=0.25','#e5a53c'),('lambda05','lambda=0.5','#2574ad'),('lambda1','lambda=1','#379679')]:
        rec=data[name]
        if not rec:continue
        axes[0].plot([r['step'] for r in rec],[r['collision_rate_nonempty'] for r in rec],'o-',ms=3,label=label,color=color)
        for r in rec:
            if r['step'] not in baseline or name=='lambda0':continue
            b=baseline[r['step']];assert r['source_order']==b['source_order']
            delta=np.array(r['f1_per_prompt'])-b['f1_per_prompt'];draws=np.random.default_rng(0).integers(0,len(delta),(2000,len(delta)))
            lo,hi=np.quantile(delta[draws].mean(1),[.025,.975]);axes[1].errorbar(r['step'],delta.mean(),yerr=[[delta.mean()-lo],[hi-delta.mean()]],fmt='o',ms=3,color=color)
        stretch_folder=(OLD/'grpo/full/dev_stretch_p1') if name=='lambda05' else R/name/'dev_stretch'
        series=[]
        for path in sorted(stretch_folder.glob('step-*.jsonl'),key=lambda p:int(p.stem.split('-')[-1])):
            by={}
            try:stretchrows=rows(path)
            except (ValueError,OSError):continue
            for r in stretchrows:by.setdefault(r['pair'].rsplit(':',1)[0],{})[r['condition']]=sum(s['long_hit'] for s in r['samples'])
            if len(by)!=187:continue
            logit=lambda k:math.log((k+.5)/(4-k+.5))
            values=[logit(v['stretched'])-logit(v['original']) for v in by.values() if len(v)==2]
            series.append((int(path.stem.split('-')[-1]),float(np.mean(values))))
        if series:axes[2].plot(*np.array(series).T,'o-',ms=3,label=label,color=color)
    for ax,title in zip(axes,['Nonempty completions with collision','Development F1 relative to lambda=0','Sampled reference log-odds']):ax.set_title(title,fontsize=9);ax.set_xlabel('GRPO update');ax.grid(alpha=.2)
    axes[0].legend(fontsize=7);fig.savefig(F/'grpo_validity_rerun.pdf');fig.savefig(F/'grpo_validity_rerun.png',dpi=160);plt.close(fig)
    states=[read(p) for p in R.glob('*-status.json')]
    save(R/'SUMMARY_STATUS.json',{'jobs':states,'curves_have_partial_runs':any(r['state']!='complete' for r in states),
        'old_exact_used':False,'main_success4_protocol_unchanged':True})
    print({name:len(v) for name,v in data.items()},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');a=p.parse_args()
    while True:
        run()
        if not a.watch:break
        states=[read(p) for p in R.glob('*-status.json')]
        if len(states)==6 and all(r['state'] in ['complete','failed'] for r in states):break
        time.sleep(45)

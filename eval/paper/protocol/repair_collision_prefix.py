from common import *
import sys
import numpy as np
sys.path.insert(0,str(P))
from bricknet import parse_sample
from bricknet.score import collision_free_prefix
changes=[]
for folder in (ROOT/'generation').iterdir():
    path=folder/'scored.jsonl'
    if not path.exists():continue
    data=rows(path);changed=False
    for r in data:
        if r['collision_free_length'] is not None:continue
        prefix=collision_free_prefix(parse_sample(r['capped_text']).tree)
        changes.append({'arm':folder.name,'mode':r['mode'],'repeat':r['repeat'],'starter_id':r['starter_id'],
            'official_collision_free_prefix':prefix,'new_bricks':None if prefix is None else max(0,prefix-1)})
        if prefix is not None:r['collision_free_length']=max(0,prefix-1);r['collision_prefix_recovered_before_missing_mesh']=True;changed=True
    if changed:
        save_rows(path,data);summary=read(folder/'metrics.json')
        draws=np.random.default_rng(20261205).integers(0,64,(10000,64))
        for mode in ['natural','no_eos']:
            group=[r for r in data if r['mode']==mode];g=summary['metrics'][mode]
            mat=np.array([[next(r['collision_free_length'] for r in group if r['repeat']==rep and r['starter_id']==i) for i in range(1,65)] for rep in range(3)],float)
            means=np.nanmean(mat,axis=0);g['collision_free_length']={'mean':float(np.nanmean(mat)),
                'ci95_starter_bootstrap':np.nanquantile(np.nanmean(means[draws],axis=1),[.025,.975]).tolist()}
            g['collision_coverage']=int(np.isfinite(mat).sum())
            for rep in range(3):g['per_repeat'][str(rep)]['collision_free_length']=float(np.nanmean(mat[rep]))
        save(folder/'metrics.json',summary)
save(ROOT/'COLLISION_PREFIX_AUDIT.json',changes);print(changes,flush=True)

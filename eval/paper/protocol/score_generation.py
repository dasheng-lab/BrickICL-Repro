from common import *
import argparse,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,str(P))
def score(r):
    from bricknet import parse_sample,serialize_tree,score_text
    from bricknet.score import collision_free_prefix
    # First 100 total bricks, including the supplied brick. Keep invalid actions for parsing.
    text='\n'.join(r['text'].splitlines()[:199])+'\n'
    parsed=parse_sample(text);n=len(parsed.tree.parts);valid=max(0,min(99,n-1))
    if n:
        _,_,collisions=score_text(serialize_tree(parsed.tree))
        clean=None if collisions is None else max(0,min([n]+collisions)-1)
        if clean is None:
            prefix=collision_free_prefix(parsed.tree)
            if prefix is not None:clean=max(0,prefix-1)
    else:collisions=[];clean=0
    return r|{'valid_length':valid,'collision_free_length':clean,'collision_indices':collisions,
        'parse_error':parsed.error,'total_parsed_bricks':n,'given_bricks':1,'capped_text':text}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('arm');a=ap.parse_args();out=ROOT/'generation'/a.arm
    if (out/'COMPLETE.json').exists():return
    records=[r for mode in ['natural','no_eos'] for repeat in range(3) for r in rows(out/f'{mode}-{repeat}.jsonl')]
    assert len(records)==384
    with ProcessPoolExecutor(max_workers=4) as pool:scored=list(pool.map(score,records,chunksize=4))
    save_rows(out/'scored.jsonl',scored);summary={}
    draws=np.random.default_rng(20261205).integers(0,64,(10000,64))
    for mode in ['natural','no_eos']:
        group=[r for r in scored if r['mode']==mode];assert len(group)==192
        d={'samples':192,'starters':64,'repeats':[0,1,2],'per_repeat':{},'collision_coverage':sum(r['collision_free_length'] is not None for r in group)}
        for key in ['valid_length','collision_free_length']:
            matrix=np.array([[next(r[key] for r in group if r['repeat']==rep and r['starter_id']==i) for i in range(1,65)] for rep in range(3)],dtype=float)
            means=np.nanmean(matrix,axis=0);d[key]={'mean':float(np.nanmean(matrix)),
                'ci95_starter_bootstrap':np.nanquantile(np.nanmean(means[draws],axis=1),[.025,.975]).tolist()}
            for rep in range(3):d['per_repeat'].setdefault(str(rep),{})[key]=float(np.nanmean(matrix[rep]))
        summary[mode]=d
    save(out/'metrics.json',{'arm':a.arm,'given_first':True,'new_bricks_only':True,'max_new_bricks':99,'metrics':summary})
    save(out/'COMPLETE.json',{'scored_samples':384,'modes':2});print(a.arm,summary['no_eos'],flush=True)
if __name__=='__main__':main()

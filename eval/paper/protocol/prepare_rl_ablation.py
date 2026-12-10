from common import *
import os,subprocess,sys,shutil
R=ROOT/'rl_ablations';R.mkdir(exist_ok=True)
code=OLD/'grpo_code';runtime=OLD/'grpo_runtime';out=R/'stretch-dev.jsonl'
sampler=runtime/'nzd-supertry/step2_sampler';sampler.mkdir(parents=True,exist_ok=True)
for name in ['sampler.py']:
    options=list((ROOT.parent.parent.parent/'sources').rglob(name))+list((P/'runs/restored_sla_20261201').rglob(name))+list((P/'scripts').rglob(name))
    assert options,'Archived sampler.py missing'
    shutil.copy2(options[0],sampler/name)
env=os.environ|{'SRC':str(runtime),'PYTHONPATH':str(P)+':'+str(code),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'}
if not out.exists() or out.stat().st_size==0:
    subprocess.run([str(P/'.conda/bin/python'),str(code/'step9_grpo/build_stretch_prompts.py'),
       '--rest-of',str(P/'runs/restored_sla_20261201/sft_train_v2'),'--n-models','4000','--out',str(out),'--workers','8'],env=env,cwd=P,check=True)
sys.path[:0]=[str(code/'step9_grpo'),str(code),str(P)];os.environ['SRC']=str(runtime)
sys.modules.pop('common',None)
import grpo
base=rows(out);converted=grpo.first_part_all(base)
pairs={r['pair'].rsplit(':',1)[0] for r in converted}
record={'raw_rows':len(base),'given_first_rows':len(converted),'given_first_pairs':len(pairs),'paper_expected_pairs':187,
 'data_sha256':sha(out),'source_models_outside_training_pool':True,
 'recipe':'Archived build_stretch_prompts.py --rest-of restored sft_train_v2 --n-models 4000 --seed 0; separate from training data construction.'}
save(R/'DEV_RECONSTRUCTION.json',record);print(record,flush=True)
assert len(converted)==374 and len(pairs)==187,'Development set differs from paper; do not silently use a different set'
save(R/'READY.json',record)

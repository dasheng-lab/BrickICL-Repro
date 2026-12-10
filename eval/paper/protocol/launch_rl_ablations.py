from common import *
import os,fcntl,time,subprocess,queue,traceback
from concurrent.futures import ThreadPoolExecutor
R=ROOT/'rl_ablations'
# These are supplementary historical training experiments, never replacements for the main 43 rows.
JOBS=[{'name':'lambda0','beta':2,'lam':0.,'first':True,'steps':400},
      {'name':'lambda025','beta':2,'lam':.25,'first':True,'steps':400},
      {'name':'lambda1','beta':2,'lam':1.,'first':True,'steps':350},
      {'name':'early_f1','beta':1,'lam':0.,'first':False,'steps':400},
      {'name':'early_f2','beta':2,'lam':0.,'first':False,'steps':400}]
JOBS.insert(0,{'name':'lambda05_stretched_eval','beta':2,'lam':.5,'first':True,'steps':400,'evaluation_only':True})
def main():
    # CPU reconstruction is checked before any GPU job is launched.
    assert read(R/'READY.json')['given_first_pairs']==187
    save(R/'plan.json',{'jobs':JOBS,'existing_lambda05':str(OLD/'grpo/full'),
       'reward':'Pose F-beta plus lambda times physical validity',
       'development_protocol':'Four samples per prompt; F1/F2 and given-first validity ablations use their respective development splits.'})
    todo=queue.Queue()
    for j in JOBS:todo.put(j)
    def worker():
        while True:
            try:job=todo.get_nowait()
            except queue.Empty:return
            name=job['name'];lock=None;gpu=None
            save(R/(name+'-status.json'),{'state':'waiting_for_free_gpu','job':job})
            while lock is None:
                for i in range(8):
                    f=(P/f'runs/recovery_gpu_lanes_20261201/gpu-{i}.lock').open('a')
                    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:f.close();continue
                    memory=int(subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
                    if memory<1024:lock=f;gpu=i;break
                    f.close()
                if lock is None:time.sleep(30)
            env=os.environ|{'CUDA_VISIBLE_DEVICES':str(gpu),'SRC':str(OLD/'grpo_runtime'),'PYTHONPATH':str(P)+':'+str(OLD/'grpo_code'),
                'GRPO_VALIDITY_WEIGHT':str(job['lam']),'VLLM_WORKER_MULTIPROC_METHOD':'spawn','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'}
            start=time.time();save(R/(name+'-status.json'),{'state':'training','gpu':gpu,'job':job,'started':start})
            cmd=[P/'.env/vllm/bin/python','-u',OLD/'grpo_code/step9_grpo/grpo.py','--start',P/'models/gallery/masked-step2000',
                '--pool',P/'runs/restored_sla_20261201/sft_train_v2','--dev',OLD/'grpo/dev/test.jsonl','--out',R/name,
                '--steps',str(job['steps']),'--gen-prompts','64','--min-groups','16','--max-draws','3','--n','16','--max-k','10',
                '--extra-parts','4','--lr','2e-5','--warmup','10','--kl','.01','--max-grad-norm','1','--lora-r','32','--lora-alpha','32',
                '--micro-tokens','32768','--logit-chunk','2048','--save-every','50','--dev-n','4','--gpu-mem','.3',
                '--max-model-len','8192','--workers','8','--seed','0','--beta',str(job['beta']),'--fail-reward','0','--loss-norm','batch','--resume']
            if job['first']:cmd+=['--first-part','--stretch-dev',R/'stretch-dev.jsonl']
            if job.get('evaluation_only'):
                cmd=[P/'.env/vllm/bin/python','-u',OLD/'grpo_code/step9_grpo/eval_stretch_dev.py',
                    '--run',OLD/'grpo/full','--steps',*map(str,range(0,401,50)),
                    '--stretch-dev',R/'stretch-dev.jsonl','--start',P/'models/gallery/masked-step2000',
                    '--dev-n','4','--beta','2','--fail-reward','0','--extra-parts','4','--lora-r','32',
                    '--gpu-mem','.3','--max-model-len','8192','--workers','8','--seed','0','--first-part']
            try:
                with (R/(name+'.log')).open('a') as log:subprocess.run(list(map(str,cmd)),env=env,cwd=P,stdout=log,stderr=subprocess.STDOUT,check=True)
                state={'state':'complete','gpu':gpu,'job':job,'seconds':time.time()-start}
            except Exception as e:state={'state':'failed','job':job,'error':repr(e),'traceback':traceback.format_exc()}
            save(R/(name+'-status.json'),state);lock.close();print(state,flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(lambda _:worker(),range(6)))
if __name__=='__main__':main()

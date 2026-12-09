from common import *
import argparse,os
class BlockEOS:
    def __init__(self,ids):self.ids=ids
    def __call__(self,prompt_tokens,output_tokens,logits):logits[self.ids]=-float('inf');return logits
def main():
    ap=argparse.ArgumentParser();ap.add_argument('arm');a=ap.parse_args()
    os.environ['VLLM_USE_V1']='0';os.environ['VLLM_WORKER_MULTIPROC_METHOD']='spawn'
    from vllm import LLM,SamplingParams
    from transformers import AutoTokenizer,GenerationConfig
    job=next(j for j in read(ROOT/'manifest.json')['groups'] if j['arm']==a.arm and j['order']=='dfs')
    out=ROOT/'generation'/a.arm;model=job['model'];starters=read(ROOT/'starters.json')['starters']
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True);cfg=GenerationConfig.from_pretrained(model,local_files_only=True)
    eos=cfg.eos_token_id;eos=sorted(set((eos if isinstance(eos,list) else [eos])+[tok.eos_token_id])-{None})
    protocol={'model':model,'adapters':job['adapters'],'starters_sha256':sha(ROOT/'starters.json'),'eos_ids':eos,
        'temperature':1.,'top_k':20,'top_p':.95,'max_new_tokens':4096,'max_new_bricks_scored':99,
        'given_first':True,'repeats':[0,1,2],'samples_per_mode':192,'modes':['natural','no_eos']}
    if (out/'protocol.json').exists():assert read(out/'protocol.json')==protocol
    else:save(out/'protocol.json',protocol)
    need=[(mode,repeat) for mode in ['natural','no_eos'] for repeat in range(3) if not (out/f'{mode}-{repeat}.jsonl').exists()]
    if not need:return
    prompts=[{'prompt_token_ids':tok.encode(s['prefix'],add_special_tokens=False)} for s in starters]
    llm=LLM(model=model,tokenizer=model,dtype='bfloat16',gpu_memory_utilization=.65,
        max_model_len=4096+max(len(p['prompt_token_ids']) for p in prompts),max_num_seqs=64,
        max_num_batched_tokens=8192,enable_prefix_caching=True,enforce_eager=True,generation_config='vllm',disable_log_stats=True)
    for mode,repeat in need:
        block=mode=='no_eos'
        params=[SamplingParams(temperature=1.,top_p=.95,top_k=20,max_tokens=4096,seed=s['decode_seed']+repeat,
            ignore_eos=True,detokenize=False,stop_token_ids=[] if block else eos,
            logits_processors=[BlockEOS(eos)] if block else None) for s in starters]
        results=llm.generate(prompts,params,use_tqdm=False);output=[]
        for s,p,r in zip(starters,prompts,results,strict=True):
            assert list(r.prompt_token_ids)==p['prompt_token_ids'];ans,=r.outputs;tokens=list(ans.token_ids)
            stopped=bool(tokens and tokens[-1] in eos)
            if block:assert not set(tokens)&set(eos) and len(tokens)==4096
            elif not stopped:assert len(tokens)==4096 or ans.finish_reason=='stop'
            if stopped:tokens.pop()
            text=tok.decode(tokens,skip_special_tokens=True)
            output.append({'arm':a.arm,'starter_id':s['id'],'prefix':s['prefix'],'repeat':repeat,
                'seed':s['decode_seed']+repeat,'mode':mode,'text':s['prefix']+text,'generated_tokens':len(tokens),'eos_emitted':stopped,'finish_reason':ans.finish_reason})
        save_rows(out/f'{mode}-{repeat}.jsonl',output);print(a.arm,mode,repeat,'64 completed',flush=True)
    save(out/'DECODED.json',{'samples':384})
if __name__=='__main__':main()

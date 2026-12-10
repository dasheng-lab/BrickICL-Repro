"""Memory-mapped paired token caches."""
import json
from pathlib import Path
import numpy as np

class Corpus:
    def __init__(self,root,split,eos):
        self.eos=eos;self.indices={};self.tokens={}
        for name in ('v2','v3'):
            self.indices[name]=[json.loads(line) for line in (root/name/f'{split}.index.jsonl').open()]
            self.tokens[name]=np.memmap(root/name/f'{split}.u32',mode='r',dtype='<u4')
    def item(self,ref):
        name=ref['dataset'];r=self.indices[name][ref['row_index']]
        ids=self.tokens[name][r['offset']:r['offset']+r['length']].astype(np.int64).tolist()
        n=r['prefix_length'];assert ids[-1]==self.eos and 0<n<len(ids)
        return {'input_ids':ids,'attention_mask':[1]*len(ids),'labels':[-100]*n+ids[n:]}

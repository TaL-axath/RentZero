"""Optional on-policy PPO auxiliary term from independent F20 branch comparisons."""
from pathlib import Path
import hashlib
import random
import torch
from torch.nn import functional as F
from training_model import tensor_batch

def export_examples(path,encoder,prefs,source_sha):
    # Store only encoded features, no pickle of live simulator objects.
    examples=[]
    for s,b,j,p,w in prefs:
        x=tensor_batch(encoder,[s],'cpu')
        examples.append((x,int(b),int(j),float(p),float(w)))
    tmp=path.with_suffix('.tmp')
    torch.save(dict(version=1,source=source_sha,schema=encoder.fingerprint,examples=examples),tmp)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()

class PreferenceReplay:
    def __init__(self,setting,encoder,device):
        self.coefficient=float(setting.get('coefficient',.02))
        self.size=int(setting.get('batch',8))
        if not (0<self.coefficient<=1 and 0<self.size<=128):raise ValueError('Invalid preference config')
        path=Path(setting['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=setting['sha256']:raise ValueError('Preference replay changed')
        blob=torch.load(path,map_location='cpu',weights_only=True)
        if blob['schema']!=encoder.fingerprint or blob['version']!=1:raise ValueError('Preference schema mismatch')
        self.examples=blob['examples']
        if not self.examples:raise ValueError('Empty preference dataset')
        for x,b,j,p,w in self.examples:
            if not (0<=b<x['action_mask'].shape[1] and 0<=j<x['action_mask'].shape[1] and b!=j
                    and x['action_mask'][0,b] and x['action_mask'][0,j] and .75<=p<=1 and 0<w<=1):
                raise ValueError('Invalid preference')
        self.device=device

    def loss(self,model,step):
        records=random.Random(71191+step).sample(self.examples,min(len(self.examples),self.size))
        inputs,b,j,p,w=zip(*records)
        packed={}
        for k in inputs[0]:
            values=[v[k] for v in inputs]
            shape=[max(dims) for dims in zip(*(v.shape for v in values))]
            shape[0]=len(values)
            pad=-1 if k in ('action_targets','action_distributions') else 0
            t=values[0].new_full(shape,pad)
            for i,v in enumerate(values):
                t[(i,)+tuple(slice(0,n) for n in v.shape[1:])]=v[0]
            packed[k]=t.to(self.device)
        logits=model(packed)['logits']
        idx=torch.arange(len(inputs),device=self.device)
        delta=logits[idx,torch.tensor(j,device=self.device)]-logits[idx,torch.tensor(b,device=self.device)]
        return self.coefficient*F.binary_cross_entropy_with_logits(delta,logits.new_tensor(p),weight=logits.new_tensor(w))

"""Isolated learner benchmark. No writes to training checkpoints or run metrics."""
import gc,json,sys,time,pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from bench_exact_ppo import load
from logical_ppo import logical_batches,optimize_group,fused_adam
from rollout_cache import RolloutCache

from packed_encoder import unsupported_reason

def main(checkpoint,packed):
    torch.set_num_threads(1);torch.manual_seed(716)
    torch.backends.cuda.matmul.allow_tf32=False
    with open(packed,'rb') as fh:states=pickle.load(fh)
    cfg,enc,model,opt=load(checkpoint)
    rng=np.random.default_rng(56)
    n=len(states)//256*256
    cache=RolloutCache(enc,states[:n],'cuda',max_mb=2048,compact=True)
    w=int(cache.na.max())
    old=torch.full((n,w),-1e9,device='cuda')
    with torch.no_grad():
        for i in range(0,n,128):
            b,_=cache.batch(np.arange(i,i+128))
            logp=model(b,encoder_dtype=torch.float16,compact_attributes=True)['logits'].log_softmax(1)
            old[i:i+128,:logp.size(1)]=logp
    acts=torch.multinomial(old.exp(),1)
    targets=dict(old_policy=old,logps=old.gather(1,acts).flatten(),actions=acts.flatten(),advantages=rng.normal(size=n),
        returns=rng.random((n,3)),entropy_coefficient=np.full(n,.004),rent=rng.random(n),income=rng.random(n),
        survival=rng.random((n,3)),survival_mask=np.zeros((n,3),bool),income_mask=rng.random(n)<.95,rent_mask=rng.random(n)<.8)
    targets={k:v.astype(np.float32) if isinstance(v,np.ndarray) and v.dtype==np.float64 else v for k,v in targets.items()}
    cache.targets={k:torch.as_tensor(v,device='cuda') for k,v in targets.items()}
    tau=torch.tensor([.1,.5,.9],device='cuda')
    results=[]
    def fetch(ids):
        return cache.batch(ids,packed=packed_mode)
    assert unsupported_reason(model.encoder,"cuda",torch.float16) is None
    from check_packed_accuracy import compare
    compare(model,cache)
    print('n',n,'avg tokens',cache.nt.mean(),'max',max(cache.nt),'action width',w,flush=True)
    for name,packed_mode,budget in [('dense',False,32768),('packed-split',True,32768),('packed-whole',True,65536),('dense-check',False,32768)]:
        del model,opt
        gc.collect();torch.cuda.empty_cache()
        cfg,enc,model,opt=load(checkpoint)
        fused_adam(opt)
        for g in opt.param_groups:g['lr']=cfg['learning_rate']*g.get('rate_scale',1.)
        groups=list(logical_batches(cache.nt,256,32768,np.random.default_rng(48),packed_padded_limit=budget if packed_mode else None))
        torch.cuda.reset_peak_memory_stats()
        elapsed=[];kl=[];retries=0
        for parts in groups:
            torch.cuda.synchronize()
            t=time.perf_counter()
            out,k,r=optimize_group(model,opt,parts,fetch,targets,cfg,tau,torch.float16,True)
            torch.cuda.synchronize()
            if out is None:break
            elapsed.append(1000*(time.perf_counter()-t));retries+=r;kl.append(k)
            if len(elapsed)==1:
                grad=torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
                if name=='dense':reference=grad
                cosine=float(F.cosine_similarity(reference,grad,dim=0))
                assert cosine>.999
        padded=sum(len(z)*int(cache.nt[z].max()) for parts in groups for z in parts)
        row=dict(name=name,ms=round(float(np.mean(elapsed[4:])),3),median_ms=round(float(np.median(elapsed[4:])),3),
            mb=round(torch.cuda.max_memory_allocated()/2**20),pieces=sum(map(len,groups)),steps=len(elapsed),
            pad_fraction=round(1-int(cache.nt.sum())/padded,4),retries=retries,kl_mean=float(np.mean(kl)),kl_max=max(kl),cosine=cosine)
        results.append(row);print(row,flush=True)
    Path('reports/packed-encoder-integrated.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main(*sys.argv[1:])

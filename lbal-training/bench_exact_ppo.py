"""Compare learner kernels on the same shuffled real states, weights and optimizer."""
import json,pickle,sys,time,gc
from pathlib import Path
from statistics import mean,median
import torch
import numpy as np
from training_model import StateEncoder,PolicyValueNet
from rollout_cache import RolloutCache
from logical_ppo import logical_batches,optimize_group,fused_adam
from layer_rates import split_rates


def load(path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    cfg=data['config']
    enc=StateEncoder();model=PolicyValueNet(enc,cfg['model'])
    model.load_state_dict(data['model']);model.cuda()
    opt=torch.optim.AdamW(model.parameters());opt.load_state_dict(data['optimizer'])
    split_rates(model,opt,cfg)
    return cfg,enc,model,opt


def main(checkpoint,packed):
    torch.set_num_threads(1);torch.manual_seed(716)
    torch.backends.cuda.matmul.allow_tf32=False
    with open(packed,'rb') as fh:states=pickle.load(fh)
    cfg,enc,model,opt=load(checkpoint)
    rng=np.random.default_rng(56)
    n=len(states)//256*256;states=states[:n]
    cache=RolloutCache(enc,states,'cuda',max_mb=2048,compact=True)
    w=int(cache.na.max())
    old=torch.full((n,w),-1e9,device='cuda')
    with torch.no_grad():
        for i in range(0,n,128):
            b,_=cache.batch(np.arange(i,i+128))
            logp=model(b,encoder_dtype=torch.float16,compact_attributes=True)['logits'].log_softmax(1)
            old[i:i+128,:logp.size(1)]=logp
    acts=torch.multinomial(old.exp(),1)
    labels=old.gather(1,acts).flatten()
    targets=dict(old_policy=old,logps=labels,actions=acts.flatten(),advantages=rng.normal(size=n),returns=rng.random((n,3)),
                 entropy_coefficient=np.full(n,.004),rent=rng.random(n),income=rng.random(n),survival=rng.random((n,3)),
                 survival_mask=np.zeros((n,3),bool),income_mask=rng.random(n)<.95,rent_mask=rng.random(n)<.8)
    targets={k:v.astype(np.float32) if isinstance(v,np.ndarray) and v.dtype==np.float64 else v for k,v in targets.items()}
    cache.targets={k:torch.as_tensor(v,device='cuda') for k,v in targets.items()}
    tau=torch.tensor([.1,.5,.9],device='cuda')
    print('real states',n,'avg tokens',cache.nt.mean(),'max',max(cache.nt),'action width',w,flush=True)
    results=[]
    for name,budget,fused,exact in [('split-old',32768,False,False),('split-exact',32768,False,True),
        ('whole-exact',65536,False,True),('whole-fused',65536,True,True),('split-fused',32768,True,True),
        ('split3-fused',11520,True,True),('split-fused-tf32',32768,True,True),('split3-fused-tf32',11520,True,True)]:
        torch.backends.cuda.matmul.allow_tf32=name.endswith('tf32')
        del model,opt
        gc.collect();torch.cuda.empty_cache()
        cfg,enc,model,opt=load(checkpoint)
        if fused:fused_adam(opt)
        cfg.update(exact_action_kl=exact,target_kl=100.)
        groups=list(logical_batches(cache.nt,256,budget,np.random.default_rng(48)))
        torch.cuda.reset_peak_memory_stats()
        elapsed=[];kl=[];retries=0
        for parts in groups:
            torch.cuda.synchronize()
            t=time.perf_counter()
            out,k,r=optimize_group(model,opt,parts,cache.batch,targets,cfg,tau,torch.float16,True)
            torch.cuda.synchronize()
            assert out is not None
            elapsed.append(1000*(time.perf_counter()-t));retries+=r;kl.append(k)
        d=dict(name=name,ms=round(mean(elapsed[4:]),3),median_ms=round(median(elapsed[4:]),3),mb=round(torch.cuda.max_memory_allocated()/2**20),
               pieces=sum(map(len,groups)),retries=retries,kl_mean=mean(kl),kl_max=max(kl))
        results.append(d);print(d,flush=True)
    Path(packed).with_suffix('.bench.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':main(*sys.argv[1:])

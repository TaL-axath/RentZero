"""Compare both FP16 learners against FP32 on the same full set of real states."""
import json,pickle,sys
from pathlib import Path
import torch
import numpy as np
from bench_exact_ppo import load
from logical_ppo import logical_batches
from rollout_cache import RolloutCache


@torch.no_grad()
def compare(model, cache):
    n=len(cache.nt)
    w=int(cache.na.max())
    def predict(dtype,packed):
        logits=torch.full((n,w),-1.e9,device='cuda')
        values=torch.empty((n,3),device='cuda')
        for parts in logical_batches(cache.nt,256,32768,np.random.default_rng(48),
                                      packed_padded_limit=65536 if packed else None):
            for ids in parts:
                b,_=cache.batch(ids,packed=packed)
                y=model(b,encoder_dtype=dtype,compact_attributes=True)
                logits[ids,:y['logits'].size(1)]=y['logits']
                values[ids]=y['values']
        return logits.double().log_softmax(-1),values
    def diff(a,b):
        lp,v=a
        other,val=b
        kl=(lp.exp()*(lp-other)).sum(-1)
        delta=(lp.exp()-other.exp()).abs().amax(-1)
        # Same random partitions for dense and packed. Each group, not a single
        # state's KL, is the acceptance unit for optimize_group.
        groups=logical_batches(cache.nt,256,32768,np.random.default_rng(48))
        batch_kl=torch.stack([kl[np.concatenate(parts)].mean() for parts in groups])
        return dict(kl=float(kl.mean()),max_kl=float(kl.max()),max_group_kl=float(batch_kl.max()),p99=float(delta.quantile(.99)),
                    max_prob=float(delta.max()),mean_prob=float(delta.mean()),
                    different_max=int((lp.argmax(-1)!=other.argmax(-1)).sum()),
                    value_rms=float((v-val).square().mean().sqrt()))
    fp32=predict(None,False)
    dense=predict(torch.float16,False)
    packed=predict(torch.float16,True)
    ref=diff(fp32,dense);test=diff(fp32,packed);change=diff(dense,packed)
    result=dict(n=n,dense_vs_fp32=ref,packed_vs_fp32=test,between_fp16=change)
    print(json.dumps(result,indent=2),flush=True)
    Path('reports/packed-accuracy.json').write_text(json.dumps(result,indent=2))
    # Quantify added error relative to the production precision, with an absolute
    # KL budget well below the 0.03 PPO stopping threshold.
    for row in (test,change):
        assert row['kl']<1.e-5 and row['max_group_kl']<.00003
        assert row['max_kl']<.001 and row['max_prob']<.02
    for k in ('kl','value_rms','p99','mean_prob'):
        assert test[k]<=1.25*ref[k]+1.e-8,(k,test[k],ref[k])


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg,enc,model,opt=load(sys.argv[1])
    with open(sys.argv[2],'rb') as f:states=pickle.load(f)
    cache=RolloutCache(enc,states,'cuda',max_mb=2048,compact=True)
    compare(model,cache)

"""Compare a split AdamW update with a full random minibatch on real encoded states."""
import sys
from copy import deepcopy
import torch
import numpy as np
from training_workers import Actor
from training_model import StateEncoder,PolicyValueNet,tensor_batch
from logical_ppo import logical_batches,optimize_group
from rollout_cache import RolloutCache


def check(path):
    torch.set_num_threads(1);torch.manual_seed(33)
    rng=np.random.default_rng(560)
    for n in (7,257,16384):
        lengths=rng.integers(20,240,n)
        groups=list(logical_batches(lengths,256,32768,rng))
        assert all(len(p)*max(lengths[p])<=32768 for g in groups for p in g)
        ids=np.concatenate([np.concatenate(g) for g in groups])
        assert np.array_equal(np.sort(ids),np.arange(n))
        assert np.ptp([sum(map(len,g)) for g in groups])<=1
        if n==16384:assert len(groups)==64
    ck=torch.load(path,weights_only=True,map_location='cpu')
    # This fixture perturbs sampled log probabilities, not the full policy.
    cfg=dict(ck['config'],native_hotspots=False,exact_action_kl=False,behavior_kl_coefficient=0.);enc=StateEncoder()
    m=PolicyValueNet(enc,cfg['model'])
    m.load_state_dict(ck['model'])
    actor=Actor(9819,cfg);plan=dict(floors=[20],weights=[1])
    row=actor.reset(plan);states=[];n=48
    for _ in range(n):
        s=row['state'];states.append(s)
        row=actor.step(s['action_labels'][0],plan)
    with torch.no_grad():
        out=m(tensor_batch(enc,states,'cpu'))
        dist=torch.distributions.Categorical(logits=out['logits'])
        act=dist.sample()
        old=dist.log_prob(act).numpy().copy()
    # Tail KL 0.1065 exceeds 0.03. Group KL 0.0133 is safe.
    old[-6:]+=.5
    t=dict(actions=act.numpy(),logps=old,advantages=rng.normal(size=n),returns=rng.normal(size=(n,3)),
           rent=rng.random(n),income=rng.random(n),survival=rng.random((n,3)),
           rent_mask=np.arange(n)>=41,income_mask=np.arange(n)<38,
           survival_mask=np.zeros((n,3),bool),entropy_coefficient=rng.random(n)*.01)
    if cfg['model'].get('action_rent'):t['action_rent_mask']=np.arange(n)>=43
    t={k:v.astype(np.float32) if v.dtype==np.float64 else v for k,v in t.items()}
    a=np.arange(n);groups=[(a,),(a[:42],a[42:]),(a[:6],a[6:42],a[42:])]
    tau=torch.tensor([.1,.5,.9])
    opt=torch.optim.AdamW(m.parameters())
    opt.load_state_dict(ck['optimizer'])
    for group in opt.param_groups:group.update(fused=False,foreach=False)
    base=None
    for parts in groups:
        model,optimizer=deepcopy((m,opt))
        cache=RolloutCache(enc,states,'cpu',t,compact=True)
        metrics,kl,retries=optimize_group(model,optimizer,parts,cache.batch,t,cfg,tau,None,True)
        assert metrics is not None and retries==0 and abs(kl-.013316)<1.e-5
        if base is None:
            base=model;reference=metrics
        else:
            torch.testing.assert_close(metrics,reference,atol=1e-5,rtol=1e-5)
            for p,q in zip(model.parameters(),base.parameters()):
                torch.testing.assert_close(p.grad,q.grad,atol=1e-5,rtol=1e-4)
                torch.testing.assert_close(p,q,atol=1e-6,rtol=1e-5)
        print('parts',list(map(len,parts)),'KL',kl,'grad norm',float(metrics[-1]))
    t['logps']+=1.
    cache=RolloutCache(enc,states,'cpu',t,compact=True)
    original=deepcopy(opt.state_dict())
    before=deepcopy(m.state_dict())
    metrics,kl,_=optimize_group(m,opt,groups[-1],cache.batch,t,cfg,tau,None,True)
    assert metrics is None and kl>.03 and all(p.grad is None for p in m.parameters())
    torch.testing.assert_close(m.state_dict(),before,atol=0,rtol=0)
    torch.testing.assert_close(opt.state_dict(),original,atol=0,rtol=0)
    print('Passed coverage, memory cap, masked losses, KL, gradients, AdamW, rejected group unchanged')


if __name__=='__main__':check(sys.argv[1])

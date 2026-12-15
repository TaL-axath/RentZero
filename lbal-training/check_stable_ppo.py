"""Check delayed win credit, exact KL gradients and split optimizer steps."""
import sys
from copy import deepcopy
import numpy as np
import torch
from train import gae,rollout_targets,return_settings
from logical_ppo import behavior_kl,action_kl,optimize_group
from training_model import StateEncoder,PolicyValueNet,tensor_batch
from training_workers import Actor
from rollout_cache import RolloutCache


def credit():
    rng=np.random.default_rng(11)
    rewards=np.zeros((5,2,3),np.float32)
    rewards[2,0,0]=1
    values=rng.random(rewards.shape,dtype=np.float32)
    dones=np.zeros((5,2),np.float32)
    dones[2,0]=1
    dones[4,0]=1
    last=rng.random((2,3),dtype=np.float32)
    args=rewards,values,dones,last,1.,.99
    a,y=gae(*args)
    for wl in (.99,.997,1.):
        adv,target=rollout_targets(*args,wl)
        np.testing.assert_array_equal(adv,a)
        np.testing.assert_array_equal(target[...,1:],y[...,1:])
        if wl==.99:np.testing.assert_array_equal(target,y)
        if wl==1.:
            np.testing.assert_allclose(target[:,0,0],[1,1,1,0,0],atol=2e-7)
            np.testing.assert_allclose(target[:,1,0],last[1,0],atol=2e-7)
    # A delayed win must reach the first state with weight lambda**distance.
    values.fill(0.)
    a,y=rollout_targets(*args,.997)
    np.testing.assert_allclose([a[0,0,0],y[0,0,0]],[.99**2,.997**2],atol=2e-7)
    for bad in (dict(win_value_lambda=1.01),dict(behavior_kl_coefficient=.1),
                dict(behavior_kl_coefficient=.1,exact_action_kl=True,ppo_batching='legacy'),
                dict(behavior_kl_coefficient=-1.,exact_action_kl=True)):
        try:return_settings(dict(gae_lambda=.99,**bad))
        except ValueError:continue
        raise AssertionError('Invalid input accepted')
    assert return_settings(dict(gae_lambda=.99))==(0.,.99)


def gradient():
    p=torch.tensor([[.5,.5,0.],[.1,.2,.7],[1.,0.,0.]])
    q=torch.tensor([[.2,.8,0.],[.1,.7,.2],[1.,0.,0.]])
    mask=p>0
    old=torch.nn.functional.pad(p.log(),(0,4),value=-1e9).requires_grad_()
    z=q.log().masked_fill(~mask,-1e9).requires_grad_()
    new=z.log_softmax(1)
    loss=behavior_kl(old,new,mask)
    torch.testing.assert_close(loss,action_kl(old,new,mask))
    loss.sum().backward()
    assert old.grad is None
    torch.testing.assert_close(z.grad,q-p)


def real_update(path):
    b=torch.load(path,map_location='cpu',weights_only=True)
    cfg=dict(b['config'],behavior_kl_coefficient=.1,native_hotspots=False)
    enc=StateEncoder()
    model=PolicyValueNet(enc,cfg['model'])
    model.load_state_dict(b['model'])
    opt=torch.optim.AdamW(model.parameters())
    opt.load_state_dict(b['optimizer'])
    for group in opt.param_groups:group.update(fused=False,lr=1.2e-5)
    actor=Actor(1827,cfg)
    plan=dict(floors=[20],weights=[1])
    row=actor.reset(plan)
    states=[]
    for _ in range(48):
        s=row['state']
        states.append(s)
        row=actor.step(s['action_labels'][0],plan)
    n=len(states)
    rng=np.random.default_rng(9)
    with torch.no_grad():
        batch=tensor_batch(enc,states,'cpu')
        z=model(batch)['logits']
        noise=torch.randn_like(z)
        def targets(scale):
            dist=torch.distributions.Categorical(logits=z+noise*scale)
            act=dist.sample()
            return dict(old_policy=dist.logits.numpy(),actions=act.numpy(),logps=dist.log_prob(act).numpy(),
                        advantages=rng.standard_normal(n,dtype=np.float32),returns=rng.random((n,3),dtype=np.float32),
                        rent=rng.random(n,dtype=np.float32),income=rng.random(n,dtype=np.float32),
                        survival=rng.random((n,3),dtype=np.float32),rent_mask=np.arange(n)>13,
                        action_rent_mask=np.arange(n)>23,income_mask=np.arange(n)<38,
                        survival_mask=np.zeros((n,3),bool),entropy_coefficient=np.full(n,.005,np.float32))
        t=targets(.2)
        bad=targets(30.)
    a=np.arange(n)
    tau=torch.tensor([.1,.5,.9])
    parts=(a[:5],a[5:38],a[38:])
    def run(data,groups,beta):
        m,o=deepcopy((model,opt))
        cache=RolloutCache(enc,states,'cpu',data,compact=True)
        metrics,kl,retries=optimize_group(m,o,groups,cache.batch,data,dict(cfg,behavior_kl_coefficient=beta),tau,None,True)
        assert not retries
        return m,o,metrics,kl
    ref,_,metrics,kl=run(t,(a,),.1)
    split,_,scores,_=run(t,parts,.1)
    legacy,_,_,_=run(t,(a,),0.)
    assert metrics is not None and 0<kl<.03
    torch.testing.assert_close(scores,metrics,atol=2e-5,rtol=2e-5)
    delta=0.
    for p,q,r in zip(ref.parameters(),split.parameters(),legacy.parameters()):
        torch.testing.assert_close(p.grad,q.grad,atol=2e-5,rtol=1e-4)
        torch.testing.assert_close(p,q,atol=2e-6,rtol=1e-5)
        if p.grad is not None:delta+=float((p.grad-r.grad).abs().sum())
    assert delta>1.e-6
    rejected,optimizer,scores,high=run(bad,parts,.1)
    assert scores is None and high>.03
    torch.testing.assert_close(rejected.state_dict(),model.state_dict(),atol=0,rtol=0)
    torch.testing.assert_close(optimizer.state_dict(),opt.state_dict(),atol=0,rtol=0)
    print('Split gradients and AdamW verified, KL',kl,'rejected KL',high,'gradient L1 change',delta)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    credit()
    gradient()
    real_update(sys.argv[1])

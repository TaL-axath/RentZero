"""Test migration, entropy gradients, forced offers, masks, swaps and PPO."""
import sys,math,torch,numpy as np
from training_workers import Actor,compact
from training_model import StateEncoder,PolicyValueNet,tensor_batch
from removal_policy import greedy_actions
from rollout_cache import RolloutCache
from migrate_symbol import migrate
from logical_ppo import optimize_group
from pure_logic import Symbol

def check_entropy(gate):
    # Compare implemented gradient against H(branch) + stopgrad(p) H(card).
    for k in (1,3,12):
        for m in (1,2):
            a=torch.zeros(m+1,dtype=torch.float64,requires_grad=True)
            t=torch.zeros(k,dtype=torch.float64,requires_grad=True)
            spec=dict(action_kinds=torch.tensor([[gate.pick]*k+[gate.skip,gate.reroll][:m]]),
                      action_mask=torch.ones(1,k+m,dtype=torch.bool),policy_head=torch.tensor([0]))
            def compare():
                y=torch.cat((a[0]+t.log_softmax(0),a[1:]))[None]
                dist=torch.distributions.Categorical(logits=y)
                regular=dist.entropy().mean()
                revised=regular+gate.entropy_correction(y,dist.probs,spec,torch.ones(1))
                truth=torch.distributions.Categorical(logits=a).entropy()+a.softmax(0)[0].detach()*torch.distributions.Categorical(logits=t).entropy()
                grad=lambda f:torch.autograd.grad(f,(a,t),retain_graph=True)
                torch.testing.assert_close(grad(revised),grad(truth),atol=1e-10,rtol=1e-9)
                return float(grad(regular)[0][0]),float(grad(revised)[0][0])
            orig,new=compare()
            if k==3 and m==1:print('balanced gate entropy derivative',orig,new)
            assert abs(new)<1e-9
            with torch.no_grad():t.normal_();a.normal_()
            compare()

def main(path):
    torch.manual_seed(72);torch.set_num_threads(2)
    src=torch.load(path,map_location='cpu',weights_only=True);new=migrate(src)
    def build(b):
        e=StateEncoder();m=PolicyValueNet(e,b['config']['model']).eval()
        m.load_state_dict(b['model']);return m,e
    old,_=build(src);m,e=build(new);cfg=new['config']
    check_entropy(m.symbol_gate)
    plan=dict(floors=[20],weights=[1]);states=[]
    for i in range(32):
        actor=Actor(367139+i,dict(cfg,native_hotspots=False));states.append(actor.reset(plan)['state'])
    env=actor.env
    def draft(cards,force=False,rolls=0,kind='symbols'):
        env.offer=dict(kind=kind,cards=cards,constraint=dict(force_pick=force),source='normal')
        env.run.phase='choose_symbol' if kind=='symbols' else 'choose_item'
        env.run.resources['rerolls']=rolls
        return compact(actor.encoder,env.observe())
    choices=['coal','banana','cat']
    states.extend([draft(choices,rolls=1),draft(choices[::-1],rolls=1),draft(choices,True),
        draft(choices,True,1),draft(['coin']),draft([],False,1),draft(choices*4),
        draft(['coffee','pool_ball'],kind='items')])
    env.run.phase='spin';env.offer=None;env.run.resources['removals']=1
    for n in (19,20,21):
        env.run.inventory=[Symbol('coin')]*n
        states.append(compact(actor.encoder,env.observe()))
    batch=tensor_batch(e,states,'cpu',compact_actions=True)
    assert set(batch['policy_head'].tolist())=={0,1,2}
    with torch.no_grad():
        prev=old(batch,compact_attributes=True);now=m(batch,compact_attributes=True)
        torch.testing.assert_close(prev['logits'],now['logits'],atol=1e-6,rtol=0)
        assert torch.equal(greedy_actions(old,prev['logits'],batch),greedy_actions(m,now['logits'],batch))
        print('migration',len(states),'max logit difference',(prev['logits']-now['logits']).abs().max().item())
        assert torch.equal(prev['values'],now['values'])
        m.symbol_gate.context[-1].bias.copy_(torch.tensor([.75,-.25,.16]))
        m.symbol_gate.scorer[-1].weight.mul_(.9)
        ref=m(batch,compact_attributes=True)['logits']
        assert torch.equal(ref[39:],prev['logits'][39:])
        assert torch.isfinite(ref).all()
        torch.testing.assert_close(ref[32,:3],ref[33,:3].flip(0),atol=2e-4,rtol=1e-5)
        torch.testing.assert_close(ref[32,3:],ref[33,3:],atol=2e-4,rtol=1e-5)
        torch.testing.assert_close(ref[32,:3].softmax(0),prev['logits'][32,:3].softmax(0))
        torch.testing.assert_close(m(tensor_batch(e,states,'cpu'))['logits'],ref,atol=2e-4,rtol=1e-5)
    y=m(batch,compact_attributes=True)['logits'][32]
    ranker=tuple(m.policy[0].parameters())
    gate=tuple(m.symbol_gate.parameters())
    def norm(obj,params):return sum(g.abs().sum().item() for g in torch.autograd.grad(obj,params,retain_graph=True))
    assert norm(y[:3].logsumexp(0),ranker)<.005 and norm(y[:3].logsumexp(0),gate)>.1
    # Use the least likely pick so the ranker gradient cannot vanish by saturation.
    conditional=y[:3].log_softmax(0)[y[:3].argmin()]
    assert norm(conditional,gate)<.005 and norm(conditional,ranker)>.1
    dist=torch.distributions.Categorical(logits=ref);a=dist.sample()
    n=len(states);t=dict(old_policy=dist.logits.numpy(),logps=dist.log_prob(a).numpy(),actions=a.numpy(),
        advantages=np.linspace(-1,1,n,dtype=np.float32),returns=np.zeros((n,3),np.float32),
        rent=np.ones(n,np.float32),rent_mask=np.ones(n,bool),income=np.ones(n,np.float32),
        income_mask=np.ones(n,bool),survival=np.ones((n,3),np.float32),survival_mask=np.zeros((n,3),bool),
        action_rent_mask=np.arange(n)>12,entropy_coefficient=np.full(n,.005,np.float32))
    cache=RolloutCache(e,states,'cpu',t,compact=True)
    opt=torch.optim.AdamW(m.parameters());opt.load_state_dict(new['optimizer'])
    for group in opt.param_groups:group.update(fused=False,foreach=False)
    # Slice the recorded old policy to the width of each microbatch as in training.
    metrics,kl,_=optimize_group(m,opt,[np.arange(10),np.arange(10,n)],cache.batch,t,cfg,torch.tensor([.1,.5,.9]),None,True)
    assert metrics is not None and kl<1.e-5 and torch.isfinite(metrics).all()
    print('passed mixed masks, conditional ranking, gradient isolation, split PPO and full KL',kl,sum(p.numel() for p in m.parameters()))
if __name__=='__main__':main(sys.argv[1])

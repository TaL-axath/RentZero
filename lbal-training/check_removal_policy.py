"""Verify timing, target ranking, entropy and snapshot compatibility with real states."""
import sys,torch,numpy as np
from training_workers import Actor,compact
from training_model import PolicyValueNet,StateEncoder,tensor_batch
from training_arrays import token_count
from pure_logic import Symbol
from pure_items import Item
from removal_policy import greedy_actions,timing_entropy_correction
from item_control_training import item_control_entropy
from train import evaluate
from rollout_cache import RolloutCache


def check(old_path,new_path):
    torch.set_num_threads(1)
    old,new=(torch.load(p,map_location='cpu',weights_only=True) for p in (old_path,new_path))
    cfg=new['config'];enc=StateEncoder()
    m0,m=[PolicyValueNet(enc,b['config']['model']).eval() for b in (old,new)]
    m0.load_state_dict(old['model']);m.load_state_dict(new['model'])
    for k,v in old['model'].items():assert torch.equal(new['model'][k],v)
    assert old['optimizer_steps_total']==new['optimizer_steps_total']
    torch.testing.assert_close(new['optimizer']['state'],old['optimizer']['state'],atol=0,rtol=0)
    torch.optim.AdamW(m.parameters()).load_state_dict(new['optimizer'])
    a=Actor(213,cfg);plan=dict(floors=[20],weights=[1])
    states=[a.reset(plan)['state']]
    for n in (12,19,20,21,27):
        a.reset(plan);run=a.env.run
        a.env.offer=None;a.env.pending.clear();run.phase='spin'
        run.resources['removals']=2
        run.inventory=[Symbol('flower') for i in range(n-3)]+[Symbol('coin'),Symbol('cherry'),Symbol('jellyfish')]
        run.items=[Item('piggy_bank',saved_value=3)]
        a.obs=a.env.observe();a._filter_controls()
        assert 'spin' in a.obs['actions'] and any(l.startswith('use:') for l in a.obs['actions'])
        states.append(compact(a.encoder,a.obs))
    b=tensor_batch(enc,states,'cpu')
    m0.eval();ref=m0(b);out=m(b)
    h=m.removal_timing
    rem=(b['action_kinds']==h.remove)&b['action_mask'];spin=(b['action_kinds']==h.spin)&b['action_mask']
    orig=ref['logits'].softmax(1);p=out['logits'].softmax(1)
    torch.testing.assert_close(out['values'],ref['values'])
    torch.testing.assert_close(p[~(rem|spin)],orig[~(rem|spin)],rtol=1e-5,atol=1.e-6)
    torch.testing.assert_close(out['logits'][0],ref['logits'][0],atol=0,rtol=0)
    for key in (ref,out):
        assert (key['logits'][~b['action_mask']]<-1.e8).all()
    def conditional(x):return x['logits'].masked_fill(~rem,-1e9).softmax(-1)
    torch.testing.assert_close(conditional(ref),conditional(out))
    rates=(rem*p).sum(1)[1:]/((spin|rem)*p).sum(1)[1:]
    torch.testing.assert_close(rates,torch.tensor([.15,.15,.30,.9,.9]))
    print('initial',rates.detach().tolist())
    cache=RolloutCache(enc,states,'cpu',compact=True)
    packed,_=cache.batch(np.arange(len(states)))
    torch.testing.assert_close(m(packed,compact_attributes=True)['logits'],out['logits'],atol=2e-5,rtol=1.e-5)
    # Even when no individual target beats spin, total removal mass does.
    example=torch.tensor([[.4,.3,.3],[.6,.2,.2]]).log()
    simple=dict(action_kinds=torch.tensor([[h.spin,h.remove,h.remove]]*2),action_mask=torch.ones_like(example,dtype=torch.bool))
    assert greedy_actions(m,example,simple).tolist()==[1,0]
    # The entropy gradient for the timing logit must not grow with target count.
    grads=[]
    for k in (1,5,25):
        z=torch.tensor(-1.5,requires_grad=True)
        scores=torch.cat((torch.nn.functional.logsigmoid(-z).view(1),(torch.nn.functional.logsigmoid(z)-np.log(k)).expand(k))).view(1,-1)
        kinds=torch.tensor([[h.spin]+[h.remove]*k]);mask=kinds>0
        b1=dict(action_kinds=kinds,action_mask=mask)
        coef=torch.tensor([.004])
        ent=item_control_entropy(scores,kinds,mask,m.toggle_kind,coef)+timing_entropy_correction(scores,scores.softmax(1),b1,h,coef,.012)
        grads.append(torch.autograd.grad(ent,z)[0].item())
    assert max(grads)-min(grads)<1.e-7 and grads[0]>0
    (-rates.log().mean()).backward()
    assert h.prior.weight.grad.abs().min()>0 and h.residual[-1].weight.grad.abs().sum()>0
    print('passed moments, labels, entropy, cache, all branches and gradients')
    c=dict(cfg,eval_episodes_per_floor=8,eval_floors=[20],eval_batch_size=8,eval_compact=True)
    r=evaluate(m,enc,c,'cpu')[0]
    print('eval',r['episodes'],r['removal_by_size'])
    assert r['removal_by_size'] and all(k=='over' or not v['removed'] for k,v in r['removal_by_size'].items())


if __name__=='__main__':check(*sys.argv[1:])

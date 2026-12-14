"""Regression and CPU microbenchmark for the split controller."""
from copy import deepcopy
from itertools import combinations,product
from time import perf_counter
import sys
import numpy as np
import torch
from training_workers import Actor,compact
from training_model import StateEncoder,PolicyValueNet,tensor_batch
from pure_controls import BOARD_ITEMS
from pure_items import Item,DATA
from pure_logic import Symbol
from frozen_board import controller,choose,propose
from board_specialist import LABELS,encode,pack
from rollout_cache import RolloutCache


def check(old_path,new_path):
    torch.set_num_threads(1)
    old,new=[torch.load(p,map_location='cpu',weights_only=True) for p in (old_path,new_path)]
    c=new['config'];net=controller(c)
    a=Actor(482227,c);plan=dict(floors=[20],weights=[1])
    m0,m=[PolicyValueNet(StateEncoder(),b['config']['model']).eval() for b in (old,new)]
    m0.load_state_dict(old['model']);m.load_state_dict(new['model'])
    assert old['optimizer_steps_total']==new['optimizer_steps_total']
    for k,v in old['model'].items():assert torch.equal(v,new['model'][k])
    for i,moments in old['optimizer']['state'].items():
        for k,v in moments.items():assert torch.equal(v,new['optimizer']['state'][i][k])
    torch.optim.AdamW(m.parameters()).load_state_dict(new['optimizer'])
    normal=a.reset(plan)['state']
    batch=tensor_batch(a.encoder,[normal],'cpu')
    for k,v in m0(batch).items():torch.testing.assert_close(v,m(batch)[k],rtol=0,atol=0)
    states=[normal];examples={};count=0
    for n in range(1,5):
        for devices in combinations(BOARD_ITEMS,n):
            for boss,spend in product((False,True),repeat=2):
                a.reset(plan);env=a.env;run=env.run
                env.offer=None;env.pending.clear();run.phase='spin'
                run.coins=500;run.boss.active=boss
                run.inventory.extend(Symbol(t) for t in ['cat','milk','archaeologist','ore','sapphire','dog','wolf','flower','bee','rain','sun','ruby','coin','cherry','rabbit','owl','cat','pearl'])
                run.items=[Item(t,saved_value=DATA[t]['values'][0]-1 if t=='oil_can' or t.endswith('_essence') else 0) for t in devices]
                a.obs=env.observe();a._filter_controls()
                trace=deepcopy(env);hp=run.boss.hp
                obs=trace.step('spin')[0]
                a.board_events=[];reward,income,_=a._step('spin')
                events=[]
                while obs['phase']=='board_modify':
                    t=obs['decision_context']['board_items'][0]
                    examples[t]=obs
                    with torch.inference_mode():full=net(pack([encode(obs)]))[0]
                    ref=LABELS[full.argmax().item()]
                    assert choose(net,obs)==ref
                    if t.endswith('_essence'):
                        assert a.obs['phase']=='board_modify' and income is None
                        best=LABELS[1+full[1:].argmax().item()]
                        s=compact(a.encoder,a.obs)
                        assert s['action_labels']==['board_skip',best]
                        assert a.encoder.kinds['board_cell'] not in s['_arrays']['token_kinds']
                        limit=DATA[t]['values'][0]
                        saved=next(it.saved_value for it in trace.run.items if it.type==t)
                        assert np.isclose(s['essence_context'][3],max(0,limit-saved)/limit)
                        assert np.isclose(s['essence_context'][2],np.arcsinh(full[1:].max().item()/5))
                        states.append(s)
                        move=best if spend else 'board_skip'
                        r,income,_=a._step(move);reward+=r
                    else:move=ref
                    events.append((t,move));obs=trace.step(move)[0]
                assert a.board_events==events and a.obs['phase']!='board_modify'
                assert run.inventory==trace.run.inventory and run.items==trace.run.items
                assert run.rng.getstate()==trace.run.rng.getstate()
                assert income==trace.last_spin_net and run.coins==trace.run.coins
                if boss:assert np.isclose(reward[2],max(0,hp-trace.run.boss.hp)/run.boss.max_hp)
                count+=1
    direct=tensor_batch(a.encoder,states,'cpu')
    out=m(direct)
    torch.testing.assert_close(out['logits'][1:,1],direct['essence_context'][1:,2]*1.7)
    assert (out['logits'][1:,0]==0).all() and (out['logits'][1:,2:]<-1e8).all()
    for small in (False,True):
        cache=RolloutCache(a.encoder,states,'cpu',compact=small)
        cached,_=cache.batch(np.arange(len(states)))
        alt=m(cached,compact_attributes=small)
        for k,v in out.items():torch.testing.assert_close(v,alt[k],atol=1e-5,rtol=1e-5)
        assert 'essence_context' not in cache.batch(np.array([0]))[0]
    (out['logits'][1:,1].mean()+out['values'].mean()).backward()
    for p in (m.timing[-1].weight,m.timing_prior.weight,m.timing_context.weight):
        assert p.grad.isfinite().all() and p.grad.abs().sum()>0
    print('Passed',count,'queues and',len(states)-1,'timing decisions. Added parameters',sum(p.numel() for p in m.parameters())-sum(p.numel() for p in m0.parameters()))
    with torch.inference_mode():
        for t in BOARD_ITEMS[1::2]:
            obs=examples[t]
            def bench(fn):
                for _ in range(10):fn()
                start=perf_counter()
                for _ in range(250):fn()
                return round((perf_counter()-start)*4000,1)
            print(t,'old/new us',bench(lambda:net(pack([encode(obs)]))[0].argmax().item()),bench(lambda:propose(net,obs)))


if __name__=='__main__':check(*sys.argv[1:])

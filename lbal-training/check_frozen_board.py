"""Regression checks for routing and one-way gate migration."""
from copy import deepcopy
import itertools,sys
import numpy as np
import torch
from training_workers import Actor,compact
from training_model import PolicyValueNet,StateEncoder,tensor_batch
from pure_controls import BOARD_ITEMS
from pure_items import DATA,Item
from pure_logic import Symbol
from frozen_board import controller,choose


def check(old_path,new_path):
    torch.set_num_threads(1)
    old,new=[torch.load(path,map_location='cpu',weights_only=True) for path in (old_path,new_path)]
    c=new['config'];plan=dict(floors=[20],weights=[1])
    net=controller(c)
    assert controller(c) is net and not net.training and not any(p.requires_grad for p in net.parameters())
    assert new['optimizer_steps_total']==old['optimizer_steps_total']
    m0,m1=[PolicyValueNet(StateEncoder(),b['config']['model']).eval() for b in (old,new)]
    m0.load_state_dict(old['model']);m1.load_state_dict(new['model'])
    assert m0.board_gate is not None and m1.board_gate is None
    for key in new['model']:assert torch.equal(new['model'][key],old['model'][key])
    names=list(dict(m0.named_parameters()))
    for i,name in enumerate(dict(m1.named_parameters())):
        for k,v in new['optimizer']['state'].get(i,{}).items():
            assert torch.equal(v,old['optimizer']['state'][names.index(name)][k])
    torch.optim.AdamW(m1.parameters()).load_state_dict(new['optimizer'])
    actor=Actor(482227,c)
    state=actor.reset(plan)['state']
    packed=tensor_batch(actor.encoder,[state],'cpu')
    with torch.no_grad():
        for key in ('logits','values'):
            torch.testing.assert_close(m0(packed)[key],m1(packed)[key])
    count=0
    for n in range(1,5):
        for devices in itertools.combinations(BOARD_ITEMS,n):
            for boss in (False,True):
                actor.reset(plan)
                env=actor.env;run=env.run
                env.offer=None;env.pending.clear();run.phase='spin'
                run.coins=500;run.boss.active=boss
                run.inventory.extend(Symbol(t) for t in ['cat','milk','archaeologist','ore','sapphire','dog','wolf','flower','bee','rain','sun','ruby','coin','cherry','rabbit','owl','cat','pearl'])
                run.items=[Item(t,saved_value=DATA[t]['values'][0]-1 if t=='oil_can' else 0) for t in devices]
                actor.obs=env.observe();actor._filter_controls()
                trace=deepcopy(env)
                obs=trace.step('spin')[0]
                actions=[]
                while obs['phase']=='board_modify':
                    move=choose(net,obs)
                    assert move in obs['actions']
                    actions.append((obs['decision_context']['board_items'][0],move))
                    obs=trace.step(move)[0]
                assert [t for t,_ in actions]==list(devices)
                hp=run.boss.hp
                actor.board_events=[]
                rewards,income,_=actor._step('spin')
                assert actor.board_events==actions and actor.obs['phase']!='board_modify'
                assert run.inventory==trace.run.inventory and run.items==trace.run.items
                assert run.rng.getstate()==trace.run.rng.getstate()
                assert income==trace.last_spin_net and run.coins==trace.run.coins
                if boss:assert np.isclose(rewards[2],max(0,hp-trace.run.boss.hp)/run.boss.max_hp)
                assert not any(x.startswith(('swap:','respin:','board_skip')) for x in actor.obs['actions'])
                count+=1
    print('Passed',count,'single/multi-device, normal/boss cases, weights, AdamW, logits, income, RNG and routing')


if __name__=='__main__':check(*sys.argv[1:])

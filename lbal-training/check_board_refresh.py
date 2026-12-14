"""Deployment test: the proposer is invariant to charge count but PPO still sees it."""
import torch,sys
from copy import deepcopy
from training_workers import Actor,compact
from training_model import StateEncoder,PolicyValueNet,tensor_batch
from pure_items import Item,DATA
from pure_logic import Symbol
from frozen_board import propose,controller,choose
from removal_policy import greedy_actions


def check(path):
    torch.set_num_threads(1)
    ck=torch.load(path,map_location='cpu',weights_only=True)
    cfg=dict(ck['config'],native_hotspots=False);enc=StateEncoder()
    model=PolicyValueNet(enc,cfg['model']).eval()
    model.load_state_dict(ck['model'])
    torch.optim.AdamW(model.parameters()).load_state_dict(ck['optimizer'])
    plan=dict(floors=[20],weights=[1])
    net=controller(cfg)
    for t in ('oil_can_essence','swapping_device_essence'):
        proposals=[];remaining=[];states=[]
        limit=DATA[t]['values'][0]
        for spent in range(limit):
            a=Actor(721761,cfg);a.reset(plan);env=a.env;run=env.run
            env.offer=None;env.pending.clear();run.phase='spin';run.coins=500
            run.inventory.extend(Symbol(s) for s in ['cat','milk','dog','wolf','sun','flower','rabbit','bee','rain','coin','cherry','owl','crab','pearl','cat','ore','archaeologist'])
            run.items=[Item(t,saved_value=spent)]
            a.obs=env.observe();a._filter_controls()
            r=a.step('spin',plan)
            s=r['state']
            assert s['action_labels'][0]=='board_skip' and len(s['action_labels'])==2
            remaining.append(float(s['essence_context'][3]))
            proposals.append(propose(net,a.obs));states.append(s)
            trace=deepcopy(a.env);move=s['action_labels'][1]
            trace.step(move);a._step(move)
            assert run.coins==trace.run.coins and run.items==trace.run.items
        assert len(set(proposals))==1 and len(set(remaining))==limit
        assert abs(remaining[0]-1)<1e-6 and abs(remaining[-1]-1/limit)<1e-6
        with torch.inference_mode():
            b=tensor_batch(enc,states,'cpu',compact_actions=True)
            scores=model(b,compact_attributes=True)['logits']
            assert scores.isfinite().all()
        print(t,limit,'counts',proposals[0],remaining[0],remaining[-1])
    print('OK',ck['update'],cfg['board_specialist']['step'])


if __name__=='__main__':check(sys.argv[1])

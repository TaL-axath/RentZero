"""Long-horizon masks, exact policy migration, and cache-release batching."""
import argparse,copy,json
from pathlib import Path
import numpy as np
import torch
from survival_aux import survival_targets
from migrate_survival import migrate_blob
from training_model import PolicyValueNet,StateEncoder,tensor_batch
from training_workers import Actor,compact
from train import minibatches


def row(before,after,done=False,won=False,boss=False):
    return dict(rent_before=before,rent_after=after,done=done,won=won,boss_before=boss)


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);args=p.parse_args()
    torch.set_num_threads(2)
    rows=[[row(5,6)],[row(6,7)],[row(7,7,True)],[row(11,12)],[row(12,12,boss=True)],[row(12,13,True,True,True)],[row(5,5)]]
    labels,mask=survival_targets(rows)
    assert labels.tolist()==[[1,1,0],[1,0,0],[0,0,0],[1,0,1],[0,0,1],[0,0,1],[0,0,0]]
    assert mask.tolist()==[[True]*3,[True]*3,[True]*3,[True,False,True],[False,False,True],[False,False,True],[False]*3]
    # A full reset in another actor lane must not alter the first actor's labels.
    other=[[r[0],row(0,0,done=True)] for r in rows]
    l,m=survival_targets(other);assert np.array_equal(l.reshape(-1,2,3)[:,0],labels)
    assert np.array_equal(m.reshape(-1,2,3)[:,0],mask)
    source=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    migrated=migrate_blob(source);e=StateEncoder()
    old=PolicyValueNet(e,source['config']['model']).eval();old.load_state_dict(source['model'])
    new=PolicyValueNet(e,migrated['config']['model']).eval();new.load_state_dict(migrated['model'])
    actor=Actor(123,dict(source['config'],native_hotspots=False,state_curriculum=None,disable_item_toggles=True))
    a=actor.reset(dict(floors=[20],weights=[1]));states=[]
    for _ in range(12):
        states.append(a['state']);a=actor.step(a['state']['action_labels'][0],dict(floors=[20],weights=[1]))
    batch=tensor_batch(e,states,'cpu')
    with torch.no_grad():before=old(batch);after=new(batch)
    for key in before:assert torch.equal(before[key],after[key]),key
    assert torch.count_nonzero(after['survival'])==0
    opt=torch.optim.AdamW(new.parameters());opt.load_state_dict(migrated['optimizer'])
    new.train();out=new(batch)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(out['survival'],torch.ones_like(out['survival']))
    loss.backward();assert new.survival_aux[-1].weight.grad.abs().sum()>0;opt.step()
    lengths=[len(s['_arrays']['token_ids']) for s in states]
    left=list(minibatches(states,4,8192,np.random.default_rng(12)))
    right=list(minibatches([],4,8192,np.random.default_rng(12),lengths))
    assert all(np.array_equal(a,b) for a,b in zip(left,right)) and len(left)==len(right)
    print(json.dumps(dict(passed=True,source_update=source['update'],states=len(states),
        checks=['rent horizon labels','no reset leakage','boss masks','unknown future masks','bit-exact policy and critics','optimizer migration','auxiliary gradients','identical minibatches after host release'])))


if __name__=='__main__':main()

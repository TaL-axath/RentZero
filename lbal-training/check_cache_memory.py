"""Check reclaim/fallback branches and unchanged cached tensors and gradients."""
import argparse
import copy
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from training_workers import Actor
from rollout_cache import RolloutCache
from training_model import StateEncoder,PolicyValueNet,tensor_batch


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True)
    config=json.loads(Path(parser.parse_args().config).read_text(encoding='utf8'))
    torch.set_num_threads(2);encoder=StateEncoder();actor=Actor(4821,config)
    plan=dict(floors=[20],weights=[1]);states=[actor.reset(plan)['state']]
    for _ in range(63):states.append(actor.step(actor.obs['actions'][0],plan)['state'])
    targets=dict(entropy_coefficient=np.asarray([.016,.01,.006,.006]*16,dtype=np.float32))
    with patch('torch.cuda.mem_get_info',side_effect=[(0,8<<30),(8<<30,8<<30)]),patch('torch.cuda.empty_cache') as release:
        cache=RolloutCache(encoder,states,'cuda',targets)
        assert cache.enabled and cache.memory_reclaimed and release.call_count==1
    for reclaim,calls in [(True,1),(False,0)]:
        with patch('torch.cuda.mem_get_info',return_value=(0,8<<30)),patch('torch.cuda.empty_cache') as release:
            denied=RolloutCache(encoder,states,'cuda',targets,reclaim_memory=reclaim)
            assert not denied.enabled and denied.reason=='device_memory_reserve'
            assert release.call_count==calls
    with patch('torch.cuda.empty_cache') as release:
        assert not RolloutCache(encoder,states,'cuda',targets,max_mb=0).enabled
        release.assert_not_called()
    for index in [np.arange(16),np.array([63,2,50,4,27])]:
        expected=tensor_batch(encoder,[states[i] for i in index],'cuda')
        actual,y=cache.batch(index)
        assert all(torch.equal(v,actual[k]) for k,v in expected.items())
        assert torch.equal(y['entropy_coefficient'],torch.as_tensor(targets['entropy_coefficient'][index],device='cuda'))
    torch.manual_seed(42);model=PolicyValueNet(encoder,config['model']).cuda();other=copy.deepcopy(model)
    a=model(expected);b=other(actual)
    assert all(torch.equal(v,b[k]) for k,v in a.items())
    for output,batch in [(a,expected),(b,actual)]:
        (sum(v.sum() for k,v in output.items() if k!='logits')+output['logits'][batch['action_mask']].sum()).backward()
    assert all((a.grad is None and b.grad is None) or torch.equal(a.grad,b.grad) for a,b in zip(model.parameters(),other.parameters()))
    print('PASS: reclaim, genuine low-memory fallback, legacy gate, cap, tensor/target alignment, outputs and gradients')


if __name__=='__main__':main()

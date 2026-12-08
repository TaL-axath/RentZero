"""Array-only transport and rollout cache preserve training tensors and gradients."""
import copy,json
from pathlib import Path
import numpy as np
import torch
from training_workers import Actor,VectorActors
from training_model import StateEncoder,PolicyValueNet,tensor_batch
from train import minibatches
from rollout_cache import RolloutCache

def main():
 torch.set_num_threads(2);root=Path(__file__).resolve().parent
 config=json.loads((root/'runs/f20-explore-001-a/config.json').read_text());config=dict(config,num_envs=2,workers=2)
 actor=Actor(887661,config);plan=dict(floors=[20],weights=[1]);states=[actor.reset(plan)['state']]
 for _ in range(127):states.append(actor.step(actor.obs['actions'][0],plan)['state'])
 lean=[{k:v for k,v in s.items() if k not in ('tokens','actions')} for s in states]
 e=StateEncoder();ref=tensor_batch(e,states,'cpu');new=tensor_batch(e,lean,'cpu')
 assert all(torch.equal(v,new[k]) for k,v in ref.items())
 batches=list(minibatches(states,16,16384,np.random.default_rng(42)))
 lean_batches=list(minibatches(lean,16,16384,np.random.default_rng(42)))
 assert all(np.array_equal(a,b) for a,b in zip(batches,lean_batches))
 y=np.arange(len(states),dtype=np.float32)
 cache=RolloutCache(e,lean,'cuda',dict(y=y));assert cache.enabled
 for idx in batches:
  original=tensor_batch(e,[states[i] for i in idx],'cuda');cached,targets=cache.batch(idx)
  assert all(torch.equal(v,cached[k]) for k,v in original.items()),'Batch tensor mismatch'
  assert torch.equal(targets['y'],torch.as_tensor(y[idx],device='cuda'))
 idx=batches[0];a=tensor_batch(e,[states[i] for i in idx],'cuda');b,_=cache.batch(idx)
 model=PolicyValueNet(e,config['model']).to('cuda');other=copy.deepcopy(model)
 out=model(a);out2=other(b)
 assert all(torch.equal(v,out2[k]) for k,v in out.items())
 loss=sum(v.sum() for k,v in out.items() if k!='logits')+out['logits'][a['action_mask']].sum()
 loss2=sum(v.sum() for k,v in out2.items() if k!='logits')+out2['logits'][b['action_mask']].sum()
 loss.backward();loss2.backward()
 for x,z in zip(model.parameters(),other.parameters()):
  assert (x.grad is None and z.grad is None) or torch.equal(x.grad,z.grad)
 assert not RolloutCache(e,lean,'cuda',max_mb=0).enabled
 empty=copy.deepcopy(states[0]);empty.pop('_arrays',None);empty['actions']=[];empty['action_labels']=[]
 for name in ('relations','relation_mask','economics','economic_mask'):
  if name in empty:empty[name]=empty[name][:0]
 for examples in ([empty],[states[-1],empty,states[0]]):
  ec=RolloutCache(e,examples,'cuda');rb=tensor_batch(e,examples,'cuda');cb,_=ec.batch(np.arange(len(examples)))
  assert all(torch.equal(v,cb[k]) for k,v in rb.items())
 old=VectorActors(dict(config,array_only_ipc=False));fast=VectorActors(dict(config,array_only_ipc=True))
 try:
  aa=old.reset(plan);bb=fast.reset(plan)
  for _ in range(20):
   x=tensor_batch(e,[r['state'] for r in aa],'cpu');z=tensor_batch(e,[r['state'] for r in bb],'cpu')
   assert all(torch.equal(v,z[k]) for k,v in x.items())
   labels=[r['state']['action_labels'][0] for r in aa];aa=old.step(labels,plan);bb=fast.step(labels,plan)
   assert [r['episode'] for r in aa]==[r['episode'] for r in bb]
 finally:old.close();fast.close()
 report=dict(passed=7,checks=['Array-only tensors equal original tensors','Minibatch order unchanged','Every cached minibatch and target tensor bit-exact','Model outputs and gradients bit-exact','Memory cap fallback','Empty and mixed action sets retain padding semantics','Spawned worker trajectories and tensors unchanged'],cache_bytes=cache.bytes)
 print(json.dumps(report,indent=2))

if __name__=='__main__':main()

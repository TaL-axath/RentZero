"""Math, masking, batching and actor checks before training."""
import json
from pathlib import Path
import numpy as np
def main():
    import torch
    from train import gae,auxiliary_targets,load_config,wilson
    from training_model import StateEncoder,PolicyValueNet,tensor_batch,numpy_batch
    from training_workers import VectorActors,Actor,pack_rows,unpack_rows
    from pure_env import PureDecisionEnv

    torch.set_num_threads(2);checks=[]
    rewards=np.zeros((3,1,3),np.float32);rewards[1,0]=[1,.5,.2]
    dones=np.array([[0],[1],[0]],np.float32);values=np.zeros_like(rewards)
    adv,ret=gae(rewards,values,dones,np.array([[.7,.3,.1]],np.float32),1.,1.)
    assert np.allclose(ret[:,0],[[1,.5,.2],[1,.5,.2],[.7,.3,.1]])
    checks.append('GAE stops at terminal reset and bootstraps rollout truncation')
    rows=[[dict(done=False,rent_event=None,income=None)],[dict(done=True,rent_event=0.,income=-1)],[dict(done=False,rent_event=None,income=None)]]
    rent,rm,income,im=auxiliary_targets(rows)
    assert rm.tolist()==[True,True,False] and im.tolist()==[True,True,False] and np.allclose(income[:2],-np.log(2))
    checks.append('Auxiliary labels do not cross resets or falsely label unfinished outcomes')
    assert wilson(0,100)[1]>.03 and wilson(100,100)[0]<.97
    config=load_config(Path(__file__).with_name('configs')/'smoke.json');encoder=StateEncoder();model=PolicyValueNet(encoder,config['model']).eval()
    env=PureDecisionEnv();env.reset();env.step('spin');a=encoder.encode(env.observe())
    env.run.resources['rerolls']=2;b=encoder.encode(env.observe())
    with torch.no_grad():single=model(tensor_batch(encoder,[a],'cpu'));batch=model(tensor_batch(encoder,[a,b],'cpu'))
    assert torch.allclose(single['logits'][0],batch['logits'][0,:len(a['actions'])],atol=2e-5)
    assert (batch['logits'][0,len(a['actions']):]<-1e8).all()
    assert batch['values'].shape==(2,3) and batch['income'].shape==(2,3)
    model.train();out=model(tensor_batch(encoder,[a,b],'cpu'));loss=out['values'].square().mean()+out['logits'][:,:2].mean()+out['income'].mean();loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    checks.append('Batch padding preserves valid logits, blocks illegal actions and gives finite gradients')
    actor=Actor(71,config);observation=actor.reset(config['curriculum'][0]);states=[a,b]
    rng=np.random.default_rng(71)
    for _ in range(64):
        state=observation['state'];states.append(state)
        observation=actor.step(state['action_labels'][int(rng.integers(len(state['action_labels'])))],config['curriculum'][0])
    # Exercise both compact numpy records and ordinary encoder lists, ragged
    # entities, padding, and the action-less terminal representation.
    empty_actions=dict(a,actions=[],action_labels=[])
    long_state=dict(a,tokens=a['tokens']*40)
    states.extend([empty_actions,long_state])
    reference=encoder.batch(states);packed=numpy_batch(encoder,states)
    for key,value in packed.items():
        assert np.array_equal(value,np.asarray(reference[key],dtype=value.dtype)),key
    assert packed['action_targets'][-2].tolist()==[-1]*packed['action_targets'].shape[1]
    try:numpy_batch(encoder,[dict(a,schema_sha256='invalid')])
    except ValueError:pass
    else:raise AssertionError('Mixed schema accepted')
    checks.append('Direct array packing exactly matches reference for mixed records, long states and empty actions')
    import pickle
    source=[dict(state=s,summary={'marker':i}) for i,s in enumerate(states)]
    restored=unpack_rows(pickle.loads(pickle.dumps(pack_rows(source))))
    roundtrip=numpy_batch(encoder,[r['state'] for r in restored])
    for key,value in packed.items():assert np.array_equal(value,roundtrip[key]),key
    assert all('values' in s['tokens'][0] for s in states)
    assert [r['summary'] for r in restored]==[r['summary'] for r in source]
    checks.append('Packed IPC round trip preserves tensors, metadata and source records')
    actors=VectorActors(dict(config,workers=2,num_envs=2))
    try:
        observations=actors.reset(config['curriculum'][0]);result=actors.step([o['state']['action_labels'][0] for o in observations],config['curriculum'][0])
        assert len(result)==2 and all(len(r['rewards'])==3 for r in result)
    finally:actors.close()
    assert all(not p.is_alive() for p in actors.processes)
    checks.append('Spawned CPU actors execute and shut down cleanly')
    train_actor=Actor(5,config);eval_actor=Actor(5,dict(config,environment_seed_offset=1_000_000_000));fresh_actor=Actor(5,dict(config,environment_seed_offset=2_000_000_000))
    for actor in (train_actor,eval_actor,fresh_actor):actor.reset(config['curriculum'][0])
    assert train_actor.game_seed<500_000_000<=eval_actor.game_seed<1_500_000_000<=fresh_actor.game_seed
    checks.append('Actual environment seeds occupy disjoint training, development and fresh-test namespaces')
    from pure_items import Item
    control=Actor(9,config);control.reset(config['curriculum'][0])
    control.env.run.items=[Item('pool_ball')];control.obs=control.env.observe()
    control._step('toggle:0')
    assert 'toggle:0' not in control.obs['actions'] and 'toggle:0' in control.env.observe()['actions']
    from evaluation_selection import SymbolSelection
    audit=SymbolSelection();obs=dict(control.obs)
    obs.update(cards=[dict(type='coin',slot=0,selectable=True)],actions=['pick:0','toggle:0'],decision_context=dict(offer_kind='symbols'))
    audit.observe(obs,'toggle:0');assert not audit.actions
    audit.observe(obs,'pick:0');assert audit.actions['decisions']==1 and audit.actions['forced_decisions']==1
    checks.append('Sampler removes idle toggle reversals; selection audit excludes controls and retains forced picks')
    from evaluation_selection import SelectionActor
    for cls in (Actor,SelectionActor):
        masked=cls(123,dict(config,disable_item_toggles=True),*([SymbolSelection()] if cls is SelectionActor else []))
        masked.reset(config['curriculum'][0])
        masked.env.run.items=[Item('pool_ball'),Item('symbol_bomb_small')]
        masked.env.offer=None;masked.env.run.phase='spin';masked.obs=masked.env.observe()
        native=list(masked.obs['actions']);masked._filter_controls()
        assert 'toggle:0' in native and 'use:1' in masked.obs['actions']
        assert masked.obs['actions']==[a for a in native if not a.startswith('toggle:')]
        for _ in range(10):
            result=masked.step(masked.obs['actions'][0],config['curriculum'][0])
            assert not any(a.startswith('toggle:') for a in result['state']['action_labels'])
    checks.append('Training and evaluation toggle mask preserves use actions and remains active across steps')
    report=dict(passed=len(checks),failed=0,checks=checks,parameters=sum(p.numel() for p in model.parameters()))
    Path(__file__).with_name('training-validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()

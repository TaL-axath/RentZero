"""Check restore, fresh-future isolation, sampling and separation of training/evaluation."""
import cash_curriculum as C
import torch,random,pickle
from train import load_config
from background_eval import cpu_eval_config
from training_workers import Actor,compact
from exploration_states import load_pool
from frozen_board import bind

def run():
    torch.set_num_threads(1)
    c=load_config(C.CONFIG)
    ck=torch.load(C.PARENT,weights_only=True,map_location='cpu')
    assert ck['update']==10983 and C.sha(C.PARENT)==c['parent_sha256']
    c=bind(c,ck['config'])
    cfg=c['state_curriculum']
    plan=dict(floors=[20],weights=[1])
    buckets=load_pool(C.HERE/cfg['path'],cfg['sha256'])
    a=Actor(324,c);b=Actor(671,c)
    rows=[r for vs in buckets.values() for r in vs]
    for i,r in enumerate(rows):
        assert r['ep']%6>=2
        C.restore_pressure(a,r)
        env,attrs=pickle.loads(r['pressure_state'])
        o=env.observe()
        assert a.obs==dict(o,coins=a.obs['coins']) and a.obs['coins']<o['coins']
        a._filter_controls()
        assert len(a.obs['actions'])>1
        assert ('reroll' in a.obs['actions'])==(r['kind']=='roll')
        assert set(a.control_toggles)==set(attrs['control_toggles'])
        assert a.env.run.rng is a.env.run.boss.rng
        if i%40==0:
            C.restore_pressure(b,r)
            assert b.future_seed!=a.future_seed
            b.env.run.coins=a.obs['coins']
            b.obs=b.env.observe();b._filter_controls()
            assert b.obs==a.obs
            assert compact(a.encoder,a.obs)['action_labels']==compact(b.encoder,b.obs)['action_labels']
    n=0
    for _ in range(900):
        s=a.reset(plan)
        entered=s['summary']['origin']=='curriculum'
        assert entered==(a.pressure_start is not None)
        n+=entered
    assert .15<n/900<.25
    v=Actor(143,cpu_eval_config(c,0,25))
    for _ in range(16):assert v.reset(plan)['summary']['origin']=='normal'
    for j in range(8):
        a.config=dict(c,state_curriculum=dict(cfg,probability=1.))
        a.reset(plan)
        previous=a.pressure_start.copy()
        while True:
            act='spin' if 'spin' in a.obs['actions'] else 'skip' if 'skip' in a.obs['actions'] else a.obs['actions'][0]
            step=a.step(act,plan)
            if step['done']:
                ep=step['episode']
                assert ep['origin']=='curriculum' and ep['pressure_start']==previous
                assert ep['pressure_paid']==int(ep['rent_paid']>ep['start_rent_paid'])
                break
    print('Verified',len(rows),'snapshots;',n,'of 900 starts; 16 normal eval starts; 8 full episodes')

if __name__=='__main__':run()

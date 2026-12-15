"""Full mid-game restore check plus randomized start and evaluation isolation tests."""
import argparse
from prepare_mixed import CONFIG,OUT,PARENT,T
from train import load_config,training_model_config
from exploration_states import load_pool,restore
from mixed_curriculum import category,SHARES
from background_eval import cpu_eval_config
from frozen_board import bind
from collections import Counter
from pathlib import Path

def run(config=CONFIG,checkpoint=PARENT):
    T.torch.set_num_threads(1)
    c=load_config(config);c['model']=training_model_config(c['model'])
    assert T.digest(checkpoint)==c['parent_sha256']
    ck=T.torch.load(checkpoint,weights_only=True,map_location='cpu')
    assert ck['update']==c['experiment']['source_update']
    assert c['experiment']['length']==c['updates']-ck['update']
    assert c['eval_updates']==[*range(ck['update']+50,c['updates'],50),c['updates']]
    c=bind(c,ck['config'])
    assert ck['config']['model']==c['model']
    cfg=c['state_curriculum']
    groups=load_pool(Path(__file__).resolve().parent/cfg['path'],cfg['sha256'])
    assert cfg['shares']==SHARES and set(groups)==set(cfg['bucket_weights'])
    a=T.Actor(644,c);b=T.Actor(643,c)
    cases=Counter()
    for key,rows in groups.items():
        for i,row in enumerate(rows):
            a.pressure_start=None;a.mixed_start=None
            restore(a,row)
            a._filter_controls()
            assert len(a.obs['actions'])>=2
            if 'prefix_state' in row:
                assert row['labels']==a.obs['actions'] and not a.pressure_start
                assert a.obs['coins']==row['coins']
            else:
                assert a.obs['coins']<a.pressure_start['original'] and row['ep']%6>=2
            if i%64==0:
                restore(b,row)
                b._filter_controls()
                assert a.future_seed!=b.future_seed
                assert b.obs==dict(a.obs,coins=b.obs['coins'])
                assert T.encode(a)['action_labels']==a.obs['actions']
            cases[category(key)]+=1
    print('checked',cases,flush=True)
    freq=Counter()
    for i in range(2500):
        r=a.reset(T.PLAN)
        name=category(r['summary']['curriculum_bucket'])
        assert (name=='normal')==(a.episode_origin=='normal')
        assert (name=='cash')==(a.pressure_start is not None)
        assert (name in ('weak','explore','history'))==(a.mixed_start is not None)
        freq[name]+=1
    for k,v in SHARES.items():assert abs(freq[k]/2500-v)<.035
    ev=T.Actor(50,cpu_eval_config(c,0,25))
    for _ in range(50):
        summary=ev.reset(T.PLAN)['summary']
        assert summary['origin']=='normal' and summary['rent_paid']==0 and not summary['curriculum_bucket']
    print('draws',freq,'50 normal evaluation starts',flush=True)
    if config==CONFIG:
        T.save(OUT/'verified.json',dict(checked=cases,draws=freq,evaluations=50,pool=cfg['sha256']))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--checkpoint',type=Path,default=PARENT)
    args=parser.parse_args()
    run(args.config,args.checkpoint)

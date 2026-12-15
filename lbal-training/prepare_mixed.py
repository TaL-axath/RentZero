"""Verify prefix shards and prepare a separate mixed-start continuation from u11285."""
from mixed_bank import DIR,OUT,OLD,PARENT,SOURCES,WIDTH,SHARDS,T,PREFIX_OFFSET
from mixed_curriculum import SHARES,category
from exploration_states import VERSION
from collections import Counter,defaultdict
import json,statistics,pickle,time
from pathlib import Path
import random

CONFIG=Path('configs/ppo_f20_mixed.json')
START=11285
LIMIT=20000
UPDATES=LIMIT-START
def read(f):return json.loads(f.read_text(encoding='utf8'))

def prepare():
    if (OUT/'metrics.jsonl').exists():raise ValueError('Mixed experiment already started')
    plan=read(DIR/'plan.json')
    assert T.digest(PARENT)=='19fed68b71eccff070dc0cd5b161075039cef55ab8b39c8345a9041f844616cf'
    assert plan['env']==T.environment_fingerprint() and plan['script']==T.digest(Path('mixed_bank.py'))
    assert plan['sources']=={s.stem:T.digest(s) for s in SOURCES}
    done=read(DIR/'done.json')
    rows=[];seeds=set();drafts=changed=0;source_counts=Counter()
    for i in range(SHARDS):
        f=pickle.loads((DIR/f'part-{i:03d}.pkl').read_bytes())
        summary=f['summary'];assert summary['shard']==i
        keys=summary['seeds'];assert not seeds.intersection(keys) and len(set(keys))==WIDTH
        seeds.update(keys)
        assert all(PREFIX_OFFSET<=s<PREFIX_OFFSET+500_000_000 for s in keys)
        for r in f['rows']:
            assert r['seed'] in keys and r['source']==summary['source']
            assert 1<=r['paid']<=11 and r['left']>=1 and r['coins']>=0
            if r['bucket']=='weak':
                assert r['coverage']<.85 and r['solvency']>=1.05 and r['coins']>=.6*r['rent'] and r['left']>=2
        source_counts[summary['source']]+=len(keys)
        drafts+=summary['drafts'];changed+=summary['changed']
        rows.extend(f['rows'])
    assert len(seeds)==done['games'] and Counter(r['bucket'] for r in rows)==done['counts']
    assert len({(r['seed'],r['action'],r['bucket']) for r in rows})==len(rows)
    assert 0<changed<drafts
    cash=OLD/'pressure.pkl'
    assert T.digest(cash)==read(OLD/'config.json')['state_curriculum']['sha256']
    pressure=pickle.loads(cash.read_bytes())
    assert pressure['environment_sha256']==plan['env'] and pressure['version']==VERSION
    for r in pressure['states']:
        assert r['ep']%6>=2
        rows.append(dict(r,bucket='cash:'+r['bucket']))
    weights={'history':18,'explore':12,'weak':12}
    weights.update({r['bucket']:1 for r in rows if r['bucket'].startswith('cash:')})
    assert set(weights)==set(r['bucket'] for r in rows)
    for k,share in SHARES.items():
        actual=.2 if k=='normal' else .8*sum(w for b,w in weights.items() if category(b)==k)/sum(weights.values())
        assert abs(share-actual)<1e-8
    pool=OUT/'starts.pkl'
    T.save(pool,dict(version=VERSION,environment_sha256=plan['env'],states=rows))
    digest=T.digest(pool)
    weak=[r for r in rows if r['bucket']=='weak']
    summary=dict(games=len(seeds),policies=source_counts,total=len(rows),counts=Counter(category(r['bucket']) for r in rows),
        unique_natural=len({(r['seed'],r['action']) for r in rows if 'seed' in r}),
        early=Counter(r['bucket'] for r in rows if r.get('paid',999)<=2),
        weak_coverage=statistics.median(r['coverage'] for r in weak),
        weak_solvency=statistics.median(r['solvency'] for r in weak),
        exploration_drafts=drafts,exploration_changes=changed,pool_sha256=digest,
        cash_sources=read(OLD/'pressure.json')['sources'],shares=SHARES)
    print(summary,flush=True);T.save(OUT/'starts.json',summary)
    cfg=dict(extends='ppo_f20_pressure.json',name=OUT.name,updates=START+UPDATES,
        parent_sha256=T.digest(PARENT),environment_seed_offset=87_000_000_000,
        eval_updates=[*range(START+50,LIMIT,50),LIMIT],
        experiment=dict(name='mixed-v1',source_run=OLD.name,source_update=START,length=UPDATES),
        state_curriculum=dict(mode='mixed-v1',probability=.8,path=pool.as_posix(),sha256=digest,
                               bucket_weights=weights,shares=SHARES))
    CONFIG.write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')
    from train import load_config,training_model_config
    live=load_config(CONFIG)
    live['model']=training_model_config(live['model'])
    original=read(OLD/'config.json')
    diff={k for k in set(original)|set(live) if live.get(k)!=original.get(k)}
    print('changes',sorted(diff))
    assert diff<=set(cfg)-{'extends'}

if __name__=='__main__':prepare()

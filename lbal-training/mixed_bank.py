"""Build fresh training-only F20 prefixes. No evaluation seeds or terminal labels enter a pool."""
import tactical_bank as T
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import hashlib,json,math,os,pickle,random,statistics,time

OLD=Path('runs/f20-pressure-u10983-20261215')
OUT=Path('runs/f20-mixed-u11285-20261215')
DIR=OUT/'prefixes'
PARENT=OLD/'paused-u11285.pt'
SOURCES=(Path('runs/f20-draft-u8750-20261214/eval-u8850.pt'),T.DEFAULT,OLD/'eval-u11000.pt',PARENT)
PREFIX_OFFSET=86_000_000_000
WIDTH=20
SHARDS=64
PROBES=8

def consider(a,kept,seen,rng,kind):
    """Reservoir across legal decision points in each rent, independent of subsequent play."""
    o=a.obs;j=o['rent_paid']
    if not 1<=j<=11 or o['boss']['active'] or o['phase'] in ('board_modify','rent_due') or not o['spins_left']:return
    if len(o['actions'])<2:return
    keys=[(kind,j)]
    if (2<=j<=10 and o['spins_left']>=2 and o['coins']>=.6*o['rent']
            and ('spin' in o['actions'] or ('skip' in o['actions'] and o['decision_context']['offer_kind']=='symbols'))):
        keys.append(('weak',j))
    for k in keys:
        seen[k]+=1
        if rng.randrange(seen[k]):continue
        kept[k]=dict(bucket=k[0],prefix_state=T.snapshot(a),paid=j,spins=o['spins'],left=o['spins_left'],
                     coins=o['coins'],rent=o['rent'],action=a.action_count,seed=a.game_seed,labels=o['actions'][:])

def weak(row):
    """Estimate current production on independent legal spins, never the actual continuation."""
    env,_=pickle.loads(row['prefix_state'])
    if env.run.phase!='spin':
        env.step('skip',revision=env.revision)
        if env.run.phase!='spin':return False
    proto=pickle.dumps(env.run,protocol=5)
    rng=random.Random(f"probe/{row['seed']}/{row['action']}")
    inc=[]
    for _ in range(PROBES):
        run=pickle.loads(proto)
        run.rng.seed(rng.getrandbits(63))
        if run.coins<1:return False
        run.spin()
        inc.append(run.coins-env.run.coins)
    j=row['paid']+1
    needed=run.floor_rules['rents'][j]/(5+j//2)
    rate=statistics.median(inc)
    row.update(net=rate,coverage=rate/needed,solvency=(row['coins']+rate*row['left'])/row['rent'])
    return row['coverage']<.85 and row['solvency']>=1.05

@T.torch.inference_mode()
def collect(shard):
    path=DIR/f'part-{shard:03d}.pkl'
    if path.exists():return pickle.loads(path.read_bytes())['summary']
    k=shard%len(SOURCES);source=SOURCES[k]
    kind='history' if (shard//len(SOURCES))%2==0 else 'explore'
    pol=T.Policy(source)
    pol.config['environment_seed_offset']=PREFIX_OFFSET
    actors=[];rows=[];wins=0;seeds=[];drafts=changed=0
    for seq in range(shard*WIDTH,(shard+1)*WIDTH):
        a=T.Actor(714000+seq,pol.config)
        state=a.reset(T.PLAN)['state']
        actors.append((a,state,{},Counter(),random.Random(381212+seq),random.Random(790403+seq)))
        seeds.append(a.game_seed)
    while actors:
        b=T.tensor_batch(pol.enc,[x[1] for x in actors],'cpu',compact_actions=True)
        z=pol.model(b,compact_attributes=True)['logits']
        ids=T.greedy_actions(pol.model,z,b).tolist()
        probs=(z/1.7).softmax(-1).numpy() if kind=='explore' else None
        todo=[]
        for i,(a,s,kept,seen,rng,draw) in enumerate(actors):
            consider(a,kept,seen,rng,kind)
            labels=s['action_labels'];idx=ids[i]
            if kind=='explore' and a.obs['decision_context']['offer_kind'] in ('symbols','items'):
                # Only drafts are heated. This avoids changing total removal mass with inventory size.
                idx=draw.choices(range(len(labels)),weights=probs[i,:len(labels)].tolist())[0]
                drafts+=1;changed+=int(idx!=ids[i])
            T.advance(a,labels[idx])
            if a.obs['terminal'] or a.obs['rent_paid']>=12:
                wins+=int(a.obs['rent_paid']>=12)
                for (bucket,_),row in kept.items():
                    if bucket=='weak' and not weak(row):continue
                    row.update(prefix_kind=kind,source=source.stem)
                    rows.append(row)
            else:todo.append((a,T.encode(a),kept,seen,rng,draw))
        actors=todo
    summary=dict(shard=shard,source=source.stem,kind=kind,seeds=seeds,entered=wins,counts=Counter(r['bucket'] for r in rows),drafts=drafts,changed=changed)
    T.save(path,dict(summary=summary,rows=rows))
    return summary

def main():
    DIR.mkdir(exist_ok=True,parents=True)
    spec=dict(sources={s.stem:T.digest(s) for s in SOURCES},env=T.environment_fingerprint(),
              script=T.digest(Path(__file__)),width=WIDTH,shards=SHARDS,offset=PREFIX_OFFSET)
    if (DIR/'plan.json').exists():assert json.loads((DIR/'plan.json').read_text())==spec
    T.save(DIR/'plan.json',spec)
    t=time.time();counts=Counter();seeds=set()
    with ProcessPoolExecutor(max_workers=12) as pool:
        for i,f in enumerate(as_completed([pool.submit(collect,s) for s in range(SHARDS)]),1):
            s=f.result();counts.update(s['counts']);seeds.update(s['seeds'])
            print(i,round(time.time()-t,1),len(seeds),counts,flush=True)
    assert len(seeds)==WIDTH*SHARDS
    T.save(DIR/'done.json',dict(games=len(seeds),counts=counts,elapsed=time.time()-t))

if __name__=='__main__':main()

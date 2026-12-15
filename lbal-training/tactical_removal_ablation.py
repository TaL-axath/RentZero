"""Matched, offline-only removal decision ablations on the earlier F20 test set."""
import tactical_match as M
import tactical_bank as T
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import json,time
from pathlib import Path
ROOT=T.ROOT
OUT=ROOT/'removal-ablation'
ARMS=('original','timing','target','combined','cash')

def play(job):
    shard,seed,n=job
    path=OUT/f'games-{shard:04d}.json'
    if path.exists():return json.loads(path.read_text())
    groups=[];records={}
    for x in range(seed,seed+n):
        a=T.Actor(x,M.policy.config)
        st=a.reset(T.PLAN)['state']
        groups.append((x,a,st,ARMS,None))
        records[x]=dict(seed=a.game_seed,stats={},events={k:[] for k in ARMS},deletions={k:[] for k in ARMS})
    while groups:
        decisions,b,out,z=M.inputs.infer([x[2] for x in groups])
        todo=[]
        for i,(seed,a,s,arms,last) in enumerate(groups):
            labels=s['action_labels'];action=labels[decisions[i]]
            record=records[seed]
            obs=a.obs;size=len(obs['symbols']);paid=obs['rent_paid']
            by_action=defaultdict(list)
            rec=None
            if 'spin' in labels and arms!=('original',):
                rec=M.proposal(a,labels,b,out,z,i,action,with_cash=True)
            joint,cash=rec or (action,action)
            timing=(action=='spin')!=(joint=='spin')
            # Only allow the indicated class of overrides, leaving other actions unchanged.
            picks=dict(original=action,combined=joint,cash=cash,
                       timing=joint if timing else action,target=action if timing else joint)
            for arm in arms:by_action[picks[arm]].append(arm)
            moves=[]
            for j,(act,roles) in enumerate(by_action.items()):
                actor=a
                if j:
                    actor=T.restore(T.Actor(seed,M.policy.config),dict(state=T.snapshot(a),labels=labels,spins=obs['spins']))
                    assert actor.obs==obs
                moves.append((actor,act,tuple(roles)))
            for actor,act,roles in moves:
                t=T.name_of(obs,act)
                if act!=action:
                    for arm in roles:
                        record['events'][arm].append([paid,size,T.name_of(obs,action),t])
                recent=last
                if act.startswith('remove:'):
                    idx=int(act[7:])
                    for arm in roles:
                        record['deletions'][arm].append([paid,size,t,idx==recent])
                    if recent is not None:recent=None if idx==recent else recent-int(idx<recent)
                T.advance(actor,act)
                nxt=actor.obs
                if nxt['spins']!=obs['spins']:recent=None
                elif act.startswith('pick:') and obs['decision_context']['offer_kind']=='symbols':
                    # Track only an unambiguous append, up to the next choice or spin.
                    recent=size if len(nxt['symbols'])==size+1 and nxt['symbols'][:-1]==obs['symbols'] and nxt['symbols'][-1]['type']==t else None
                if nxt['terminal']:
                    for arm in roles:
                        record['stats'][arm]=dict(won=int(nxt['won']),paid=nxt['rent_paid'],boss=int(actor.boss_seen),
                                                  rolls=actor.rerolls,removals=actor.removals)
                else:todo.append((seed,actor,T.encode(actor),roles,recent))
        groups=todo
    result=list(records.values())
    assert all(set(g['stats'])==set(ARMS) for g in result)
    T.save(path,result)
    return result

def summary(gs):
    old={g['seed']:g for f in (ROOT/'matches').glob('match-*.json') for g in json.loads(f.read_text())}
    assert len({g['seed'] for g in gs})==len(gs)
    stats=dict(games=len(gs),baseline_mismatch=sum(old[g['seed']]['stats']['original']!=g['stats']['original'] for g in gs),
               combined_mismatch=sum(old[g['seed']]['stats']['remove']!=g['stats']['combined'] for g in gs))
    base=np.array([g['stats']['original']['won'] for g in gs])
    for arm in ARMS:
        rows=[g['stats'][arm] for g in gs]
        wins=np.array([r['won'] for r in rows])
        events=[x for g in gs for x in g['events'][arm]]
        deletions=[x for g in gs for x in g['deletions'][arm]]
        assert len(deletions)==sum(r['removals'] for r in rows)
        diff=wins-base
        stats[arm]=dict(wins=int(wins.sum()),entered=sum(r['boss'] for r in rows),death=Counter('boss' if r['boss'] else r['paid']+1 for r in rows if not r['won']),
            changed_games=sum(bool(g['events'][arm]) for g in gs),edits=len(events),
            decision=Counter('extra' if x[2]=='spin' else 'defer' if x[3]=='spin' else 'target' for x in events),
            gain=int((diff>0).sum()),loss=int((diff<0).sum()),pp=100*float(diff.mean()),half95=196*float(diff.std())/np.sqrt(max(len(gs)-1,1)),
            total=len(deletions),sizes=Counter('under' if x[1]<20 else 'full' if x[1]==20 else 'over' for x in deletions),
            just_added=Counter(x[2] for x in deletions if x[3]),top=Counter(x[2] for x in deletions).most_common(10))
    return stats

if __name__=='__main__':
    plan=json.loads((ROOT/'matches/plan.json').read_text())
    assert T.digest(T.DEFAULT)==plan['policy'] and T.digest(ROOT/'experts/remove.pt')==plan['experts']['remove']
    OUT.mkdir(exist_ok=True)
    spec=dict(source=plan,arms=list(ARMS),threshold=.01)
    if (OUT/'plan.json').exists():assert spec==json.loads((OUT/'plan.json').read_text())
    T.save(OUT/'plan.json',spec)
    games=[];t=time.time()
    with ProcessPoolExecutor(11,initializer=M.init,initargs=(T.DEFAULT,ROOT,'experts')) as pool:
        jobs=[pool.submit(play,(j,plan['seed']+plan['batch']*j,plan['batch'])) for j in range(384//plan['batch'])]
        for f in as_completed(jobs):
            games.extend(f.result())
            s=summary(games);T.save(OUT/'summary.json',s)
            print(len(games),round(time.time()-t,2),s['baseline_mismatch'],s['combined_mismatch'],flush=True)
    assert len(games)==384

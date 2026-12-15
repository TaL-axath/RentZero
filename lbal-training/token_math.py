"""F20 token timing ablation. CPU only. No change to training, action masks or the client."""
import tactical_bank as T
import argparse,json,time,os
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from functools import lru_cache
from pure_draft import rent_guarantees
from pure_probabilities import symbol_offer_distribution
from rent_features import budget,FIELDS
import numpy as np

ARMS=('original','no_remove','no_roll','neither','math_remove','math_roll','math_both')
DELTA=FIELDS.index('delta_period')

@lru_cache(maxsize=512)
def rare_slots(paid,luck,count,forced):
    # Fresh rerolls keep exact forced rarities, including post-rent offers.
    dist=symbol_offer_distribution(rent_paid=paid,multiplier=luck,count=count,
                                   forced=dict(forced_rarity=forced))
    return sum(dist['expected_counts'][2:])

def spend_roll(obs):
    c=obs['decision_context']
    uses=obs['resources']['rerolls']//c['token_costs']['reroll']
    paid=obs['rent_paid']
    if uses>=2 or paid>=12 or obs['boss']['active']:return True
    n=c['symbol_count']
    fixed=tuple(c['offer_constraint'].get('forced_rarity',()))
    now=rare_slots(paid,c['rarity_multiplier'],n,fixed)
    # Approximate the next post-rent window with baseline luck and no intervening events.
    future=rare_slots(paid+1,1.,n,tuple(rent_guarantees(paid+1)[:n]))
    return now>=future-1e-8

def spend_remove(obs,state,index):
    if obs['boss']['active'] or obs['rent_paid']>=12 or not obs['rent']:
        return len(obs['symbols'])>20
    b=state.get('budget')
    if b is None:b=budget(obs)
    # asinh(delta/5) has the sign of the change in expected cash by rent.
    return b[index,DELTA]>1e-6

def decide(obs,s,z,idx,arms):
    labels=s['action_labels']
    action=labels[idx]
    moves=defaultdict(list)
    if len(arms)==1 and arms[0]=='original':return {action:arms}
    if 'reroll' in labels:
        alt=labels[max((j for j,x in enumerate(labels) if x!='reroll'),key=z.__getitem__)]
        timed='reroll' if alt=='skip' and spend_roll(obs) else alt
        off,math='no_roll','math_roll'
    elif 'spin' in labels and (action=='spin' or action.startswith('remove:')):
        targets=[j for j,x in enumerate(labels) if x.startswith('remove:')]
        if not targets:return {action:arms}
        alt=labels[max((j for j,x in enumerate(labels) if not x.startswith('remove:')),key=z.__getitem__)]
        best=max(targets,key=z.__getitem__)
        timed=labels[best] if spend_remove(obs,s,best) else alt
        off,math='no_remove','math_remove'
    else:return {action:arms}
    for k in arms:
        x=alt if k in (off,'neither') else timed if k in (math,'math_both') else action
        moves[x].append(k)
    return moves

def init(path,offset):
    global policy
    if os.name=='nt':
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    else:os.nice(5)
    policy=T.Policy(path)
    policy.config['environment_seed_offset']=offset

@T.torch.inference_mode()
def play(job):
    output,first,count=job
    if output.is_file():return json.loads(output.read_text())
    rows={};groups=[]
    for seed in range(first,first+count):
        a=T.Actor(seed,policy.config)
        start=a.reset(T.PLAN)['state']
        groups.append((seed,a,start,ARMS))
        rows[seed]=dict(seed=a.game_seed,stats={},counts={k:Counter() for k in ARMS})
    while groups:
        b=T.tensor_batch(policy.enc,[x[2] for x in groups],'cpu',compact_actions=True)
        logits=policy.model(b,compact_attributes=True)['logits']
        ids=T.greedy_actions(policy.model,logits,b).tolist()
        values=logits.numpy()
        todo=[]
        for i,(seed,a,s,arms) in enumerate(groups):
            obs=a.obs;labels=s['action_labels'];original=labels[ids[i]]
            choices=decide(obs,s,values[i],ids[i],arms)
            branches=[]
            for j,(act,roles) in enumerate(choices.items()):
                actor=a
                if j:
                    actor=T.restore(T.Actor(seed,policy.config),dict(state=T.snapshot(a),labels=labels,spins=obs['spins']))
                    assert actor.obs==obs
                branches.append((actor,act,tuple(roles)))
            for actor,act,roles in branches:
                for role in roles:
                    c=rows[seed]['counts'][role]
                    if act!=original:c['overrides']+=1
                    if act.startswith('remove:') and len(obs['symbols'])<=20:c['small']+=1
                    if act=='reroll':
                        r=obs['decision_context']['offer_constraint'].get('forced_rarity',())
                        if set(r)&{'rare','very_rare'}:c['rare']+=1
                T.advance(actor,act)
                o=actor.obs
                if o['terminal']:
                    for role in roles:
                        rows[seed]['stats'][role]=dict(won=int(o['won']),paid=o['rent_paid'],boss=int(actor.boss_seen),
                                                        rolls=actor.rerolls,removals=actor.removals)
                else:todo.append((seed,actor,T.encode(actor),roles))
        groups=todo
    result=list(rows.values())
    for r in result:
        assert set(r['stats'])==set(ARMS)
        assert all(r['stats'][k]['removals']==0 for k in ('neither','no_remove'))
        assert all(r['stats'][k]['rolls']==0 for k in ('neither','no_roll'))
    T.save(output,result)
    return result

def summary(rows):
    n=len(rows)
    assert len({r['seed'] for r in rows})==n
    result=dict(games=n)
    baseline=np.array([r['stats']['original']['won'] for r in rows])
    for k in ARMS:
        stats=[r['stats'][k] for r in rows]
        wins=np.array([x['won'] for x in stats])
        d=wins-baseline
        ctr=Counter()
        for r in rows:ctr.update(r['counts'][k])
        result[k]=dict(wins=int(wins.sum()),rate=float(wins.mean()),gain=int((d>0).sum()),loss=int((d<0).sum()),
                       pp=float(100*d.mean()),half95=float(196*d.std()/np.sqrt(max(1,n-1))) if n>1 else None,
                       boss=sum(x['boss'] for x in stats),removals=sum(x['removals'] for x in stats),
                       rolls=sum(x['rolls'] for x in stats),**ctr)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,default=Path('runs/f20-stable-u10200-20261215/paused-u10983.pt'))
    p.add_argument('--out',type=Path,default=Path('runs/token-math-u10983-v1'))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--batches',type=int,default=16)
    p.add_argument('--seed',type=int,default=241208)
    args=p.parse_args()
    assert min(args.workers,args.batch,args.batches)>0
    offset=84000000000
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    spec=dict(policy=T.digest(args.checkpoint),script=T.digest(Path(__file__)),seed=args.seed,
              batch=args.batch,arms=list(ARMS),offset=offset,environment=T.environment_fingerprint())
    if (out/'plan.json').exists():assert json.loads((out/'plan.json').read_text())==spec
    T.save(out/'plan.json',spec)
    rows=[];t=time.time()
    T.save(out/'status.json',dict(started=t,total=args.batches*args.batch,workers=args.workers,pid=os.getpid()))
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(args.checkpoint,offset)) as pool:
        jobs=[pool.submit(play,(out/f'games-{j:04}.json',args.seed+j*args.batch,args.batch)) for j in range(args.batches)]
        for f in as_completed(jobs):
            rows.extend(f.result())
            result=summary(rows)
            T.save(out/'summary.json',result)
            print(len(rows),round(time.time()-t,2),{k:result[k]['wins'] for k in ARMS},flush=True)
    assert len(rows)==args.batch*args.batches
    T.save(out/'status.json',dict(started=t,finished=time.time(),total=len(rows),workers=args.workers,pid=os.getpid()))

if __name__=='__main__':main()

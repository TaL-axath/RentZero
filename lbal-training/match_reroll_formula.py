"""Paired full games on unseen F20 seeds. Never modify checkpoints or PPO actors."""
import tactical_bank as T
import reroll_formula as R
from reroll_data import OUT,low_priority,read
import token_math as H
import argparse,time,os
import numpy as np
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path

ARMS=('original','hand','formula','adjusted')
DEFAULT=Path('runs/f20-pressure-u10983-20261215/eval-u11000.pt')
OFFSET=85000000000
def init(checkpoint,params):
    global policy,models
    low_priority()
    policy=T.Policy(checkpoint)
    policy.config['environment_seed_offset']=OFFSET
    models=params

def choose(obs,labels,z,base,rent,roles,counts):
    if 'reroll' not in labels:return {base:roles}
    alt=labels[max((j for j,x in enumerate(labels) if x!='reroll'),key=z.__getitem__)]
    moves=dict.fromkeys(roles,base)
    if 'hand' in roles:
        moves['hand']='reroll' if alt=='skip' and H.spend_roll(obs) else alt
    active=R.eligible(obs)
    if active and ('formula' in roles or 'adjusted' in roles):
        action,x=R.terms(obs,labels,z,rent)
        assert action==alt
        for k in ('formula','adjusted'):
            if k in roles:moves[k]='reroll' if R.score(models[k],x)>0 else alt
    result=defaultdict(list)
    ctx=obs['decision_context']
    band='multi' if obs['resources']['rerolls']//ctx['token_costs']['reroll']>1 else 'one'
    if set(ctx['offer_constraint'].get('forced_rarity',()))&{'rare','very_rare'}:band+='_rare'
    for k,a in moves.items():
        result[a].append(k)
        c=counts[k];c['roll_options']+=1
        if active:
            c['eligible']+=1
            c[band+'_options']+=1
            if a=='reroll':c[band+'_spent']+=1
        if a!=base:
            c['extra' if a=='reroll' else 'held']+=1
            if not active:c['exception_changes']+=1
            assert a in (alt,'reroll') and base in (alt,'reroll')
        if a=='reroll':
            c['rare']+=int(band.endswith('_rare'))
            c['multi']+=int(band.startswith('multi'))
            c['post']+=int(ctx['offer_source']=='post_rent')
            c['repeat']+=int(ctx['offer_source']=='reroll')
    return result

@T.torch.inference_mode()
def play(job):
    path,first,n=job
    if path.exists():return read(path)
    rows={};groups=[]
    for seed in range(first,first+n):
        a=T.Actor(seed,policy.config)
        s=a.reset(T.PLAN)['state']
        groups.append((seed,a,s,ARMS))
        rows[seed]=dict(seed=a.game_seed,stats={},counts={k:Counter() for k in ARMS})
    while groups:
        b=T.tensor_batch(policy.enc,[s for _,_,s,_ in groups],'cpu',compact_actions=True)
        pred=policy.model(b,compact_attributes=True)
        ids=T.greedy_actions(policy.model,pred['logits'],b).tolist()
        raw=pred['logits'].numpy();rent=pred['rent'].sigmoid().tolist()
        todo=[]
        for i,(seed,a,s,arms) in enumerate(groups):
            o=a.obs;labels=s['action_labels'];base=labels[ids[i]]
            moves=choose(o,labels,raw[i],base,rent[i],arms,rows[seed]['counts'])
            copies=[]
            for j,(act,roles) in enumerate(moves.items()):
                actor=a
                if j:
                    actor=T.restore(T.Actor(seed,policy.config),dict(state=T.snapshot(a),labels=labels,spins=o['spins']))
                    assert actor.obs==o
                copies.append((actor,act,tuple(roles)))
            for actor,act,roles in copies:
                T.advance(actor,act)
                obs=actor.obs
                if obs['terminal']:
                    for k in roles:
                        assert k not in rows[seed]['stats']
                        rows[seed]['stats'][k]=dict(won=int(obs['won']),paid=obs['rent_paid'],boss=int(actor.boss_seen),
                            rolls=actor.rerolls,left=obs['resources']['rerolls'],removals=actor.removals)
                else:todo.append((seed,actor,T.encode(actor),roles))
        groups=todo
    result=list(rows.values())
    assert all(set(r['stats'])==set(ARMS) for r in result)
    T.save(path,result)
    return result

def compare(rows,k,ref):
    d=np.array([r['stats'][k]['won']-r['stats'][ref]['won'] for r in rows])
    return dict(gain=int((d>0).sum()),loss=int((d<0).sum()),pp=100*float(d.mean()),
                half95_pp=float(196*d.std(ddof=1)/np.sqrt(len(d))) if len(d)>1 else None)

def summarize(rows):
    n=len(rows)
    assert len({r['seed'] for r in rows})==n
    result=dict(n=n)
    for k in ARMS:
        stats=[r['stats'][k] for r in rows]
        counts=Counter()
        for r in rows:counts.update(r['counts'][k])
        assert not counts['exception_changes'] or k=='hand'
        wins=sum(s['won'] for s in stats)
        rolls=sum(s['rolls'] for s in stats)
        result[k]=dict(wins=wins,rate=wins/n,rolls=rolls,rolls_per_game=rolls/n,rare_share=counts['rare']/max(1,rolls),
                       left_per_game=sum(s['left'] for s in stats)/n,boss=sum(s['boss'] for s in stats),
                       counters=counts,vs_original=compare(rows,k,'original'),vs_hand=compare(rows,k,'hand'))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT/'eval-u11000')
    p.add_argument('--checkpoint',type=Path,default=DEFAULT)
    p.add_argument('--seed',type=int,default=190531)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--batches',type=int,default=24)
    a=p.parse_args()
    low_priority()
    d=a.out;d.mkdir(exist_ok=True,parents=True)
    fit=read(OUT/'fit.json')
    assert fit['formula']==T.digest(Path(R.__file__)) and fit['env']==T.environment_fingerprint()
    assert min(a.workers,a.batch,a.batches)>0
    spec=dict(checkpoint=T.digest(a.checkpoint),fit=T.digest(OUT/'fit.json'),script=T.digest(Path(__file__)),
              hand=T.digest(Path(H.__file__)),seed=a.seed,offset=OFFSET,batch=a.batch,arms=list(ARMS))
    if a.checkpoint==DEFAULT:assert spec['checkpoint']=='928ec3801364e262aed3b77934189239d1c696e13e72f12a490f5eda42899e7c'
    if (d/'plan.json').exists():assert read(d/'plan.json')==spec
    T.save(d/'plan.json',spec)
    params={k:v['params'] for k,v in fit['models'].items()}
    rows=[];t=time.time()
    def update(done):
        T.save(d/'progress.json',dict(pid=os.getpid(),started=t,elapsed=time.time()-t,workers=a.workers,
                                       complete=done,games=len(rows),total=a.batch*a.batches))
    update(False)
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(a.checkpoint,params)) as pool:
        jobs=[pool.submit(play,(d/f'games-{i:04d}.json',a.seed+i*a.batch,a.batch)) for i in range(a.batches)]
        for f in as_completed(jobs):
            rows.extend(f.result())
            s=summarize(rows)
            T.save(d/'summary.json',s)
            update(False)
            print(len(rows),round(time.time()-t,2),{k:s[k]['wins'] for k in ARMS},flush=True)
    assert len(rows)==a.batch*a.batches
    update(True)

if __name__=='__main__':main()

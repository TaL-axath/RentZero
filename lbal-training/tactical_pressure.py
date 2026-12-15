"""Does lower starting cash reveal meaningful differences between removal choices?"""
import tactical_bank as T
import tactical_fork as F
from pathlib import Path
from itertools import groupby
import time,pickle,json,random,statistics,collections,multiprocessing as mp
import numpy as np

ROOT=T.ROOT
OUT=ROOT/'pressure'
REPS=range(20000,20012)
def pairs():
    bank={(r['ep'],r['id']):r for r in F.rows_in(ROOT,24)}
    plan=json.loads((ROOT/'rent1/plan.json').read_text())
    assert plan['horizon']==1 and not set(plan['reps']).intersection(REPS)
    candidates=collections.defaultdict(list)
    n=easy=tied=rich=0
    for file in sorted((ROOT/'rent1').glob('fork-*.pkl')):
        start=int(file.stem[5:])
        for idx,records in groupby(pickle.loads(file.read_bytes()),key=lambda x:x[0]):
            ep,key,moves=plan['episodes'][start+idx]
            r=bank[ep,key]
            if r['kind']!='remove' or r['paid']>=12:continue
            n+=1
            seq=list(records)
            rates=[sum(t[3][0][0] for t in seq if t[1]==j) for j in range(len(moves))]
            easy+=min(rates)==len(plan['reps'])
            tied+=min(rates)==max(rates)
            if min(t[3][0][1] for t in seq)<1.5:continue
            rich+=1
            if r['coins']<r['rent']:continue
            # Use only the six old SPIN trials to estimate a plausible rent shortfall.
            paid=statistics.median(t[3][0][2] for t in seq if t[1]==0)
            cash=max(1,r['coins']-round(paid))
            if cash<r['coins']:candidates[ep].append((r,cash))
    rng=random.Random(34215)
    chosen=[rng.choice(candidates[e]) for e in sorted(candidates)]
    rng.shuffle(chosen)
    rows=[]
    for r,cash in chosen:
        env,attrs=pickle.loads(r['state'])
        old=env.observe()
        env.run.coins=cash
        changed=env.observe()
        assert dict(old,coins=cash)==changed
        rows.extend([r,dict(r,coins=cash,state=pickle.dumps((env,attrs),protocol=5))])
    return rows,dict(all_states=n,all_pass=easy,equal_pass=tied,capped=rich,covered_capped=sum(map(len,candidates.values())),sample=len(chosen))

def summarize(raw):
    out={}
    for k in ['regular','pressure']:
        records=[r[k] for r in raw]
        n=len(records)
        d=np.array([r['spin_diff'] for r in records])
        sd=np.array([r['split'] for r in records])
        nonzero=(sd[:,0]!=0)&(sd[:,1]!=0)
        out[k]=dict(n=n,capped=sum(r['capped'] for r in records),all_pass=sum(r['all_pass'] for r in records),
                    distinct=sum(r['distinct'] for r in records),cash=statistics.median(r['start'] for r in records),
                    rate=float(np.mean([r['survival'] for r in records])),diff_mean=float(d.mean()),
                    informative=int(nonzero.sum()),agree=int(((sd[:,0]*sd[:,1])>0).sum()),
                    cash_signal=sum(r['cash_signal'] for r in records))
    return out

def run():
    rows,stats=pairs()
    print(stats,flush=True)
    cfg=json.loads((ROOT/'bank.json').read_text())
    assert T.digest(T.DEFAULT)==cfg['checkpoint'] and T.environment_fingerprint()==cfg['env']
    OUT.mkdir(exist_ok=True)
    plan=dict(stats=stats,spec=cfg,seeds=list(REPS),roots=[[x['ep'],x['id'],x['coins']] for x in rows])
    if (OUT/'plan.json').exists():assert json.loads((OUT/'plan.json').read_text())==plan
    T.save(OUT/'plan.json',plan)
    pol=T.Policy(T.DEFAULT,cfg['native']);pol.model.to('cuda')
    ctx=mp.get_context('spawn');pool=[];start=time.time();records=[]
    try:
        for _ in range(8):
            p,c=ctx.Pipe()
            proc=ctx.Process(target=F.worker,args=(c,pol.config,12,1),daemon=True)
            proc.start();c.close();pool.append((proc,p))
        for first in range(0,len(rows),96):
            part=rows[first:first+96]
            path=OUT/f'pair-{first:04d}.pkl'
            if path.exists():result=pickle.loads(path.read_bytes())
            else:
                result,n=F.evaluate(pool,pol,'cuda',part,REPS)
                T.save(path,result)
            for i,seq in groupby(result,key=lambda t:t[0]):
                row=part[i];moves=row['moves']
                outcomes={(j,t):hist[0] for _,j,t,hist,*rest in seq}
                x=np.array([[outcomes[j,t] for t in REPS] for j in range(len(moves))])
                win=x[:,:,0];cov=x[:,:,1];rate=win.mean(1)
                u=.90*np.clip(cov,0,1)+.1*np.clip((cov-1)/.5,0,1)
                if not i%2:records.append(dict(ep=row['ep'],id=row['id'],names=row['names'],size=row['size']))
                records[-1]['pressure' if i%2 else 'regular']=dict(start=row['coins'],survival=float(win.mean()),
                    capped=bool(cov.min()>=1.5),all_pass=bool(win.min()==1),distinct=bool(np.ptp(rate)>0),
                    cash_signal=bool(np.ptp(u.mean(1))>.01),spin_diff=float(rate[1]-rate[0]),
                    split=(win[1]-win[0]).reshape(2,-1).mean(1).tolist(),rates=rate.tolist())
            T.save(OUT/'records.json',records)
            T.save(OUT/'summary.json',dict(screen=stats,
                actual_paths=sum(len(r['names']) for r in records)*len(REPS)*2,elapsed=round(time.time()-start),**summarize(records)))
            print(len(records),round(time.time()-start),flush=True)
    finally:
        for proc,p in pool:
            if proc.is_alive():
                try:p.send(None)
                except (EOFError,OSError):pass
            p.close()
        for proc,p in pool:proc.join(4)

if __name__=='__main__':run()

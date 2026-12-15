"""Reproduce frozen actions and attach paired one-rent outcomes, without training on test games."""
import tactical_bank as T
import reroll_formula as R
import os,time,pickle,json
from pathlib import Path
from itertools import groupby
from collections import Counter
import numpy as np

OUT=Path('runs/reroll-linear-v1')
def low_priority():
    if os.name=='nt':
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    else:os.nice(5)

def read(path):return json.loads(path.read_text(encoding='utf8'))
def collect(root,cp,out):
    t=time.time()
    low_priority()
    folder=root/'rent1'
    plan=read(folder/'plan.json');spec=read(root/'bank.json')
    assert plan['bank']==spec and plan['horizon']==1
    assert T.digest(cp)==spec['checkpoint'] and T.environment_fingerprint()==spec['env']
    assert read(folder/'progress.json')['states']==len(plan['episodes'])
    policy=T.Policy(cp,spec['native'])
    actors=[T.Actor(i,policy.config) for i in range(24)]
    table={}
    for file in sorted(folder.glob('fork-*.pkl')):
        for idx,group in groupby(pickle.loads(file.read_bytes()),key=lambda z:z[0]):
            ep,key,moves=plan['episodes'][int(file.stem[5:])+idx]
            if moves[-1]!='reroll':continue
            assert (ep,key) not in table and len(moves)==2
            pairs={}
            for i,j,r,h,n,removals,rolls,terminal,v in group:
                assert i==idx and len(h)==1 and (j,r) not in pairs and 0<=v<=1
                pairs[j,r]=(v,h[0][0])
            assert len(pairs)==2*len(plan['reps'])
            # Column 0 is the best legal non-roll. Column 1 spends one token now.
            table[ep,key]=(moves,[[pairs[j,r] for r in plan['reps']] for j in (0,1)])
    data=[];dropped=Counter()
    for file in sorted(root.glob('bank-*.pkl')):
        chosen=[]
        for r in pickle.loads(file.read_bytes()):
            if r['kind']!='roll':continue
            if r['paid']>=12:
                dropped['boss']+=1
                continue
            assert r['moves']==table[r['ep'],r['id']][0]
            chosen.append(r)
        for start in range(0,len(chosen),len(actors)):
            states=[];included=[]
            for a,r in zip(actors,chosen[start:start+len(actors)]):
                T.restore(a,r)
                if not R.eligible(a.obs):
                    dropped['special']+=1
                    continue
                states.append(T.encode(a));included.append((a.obs,r))
            if not states:continue
            with T.torch.inference_mode():
                b=T.tensor_batch(policy.enc,states,'cpu',compact_actions=True)
                result=policy.model(b,compact_attributes=True)
                raw=result['logits'].numpy()
                prob=result['rent'].sigmoid().tolist()
            for i,(obs,r) in enumerate(included):
                alt,x=R.terms(obs,r['labels'],raw[i],prob[i])
                assert r['moves'][0]==alt
                assert r['labels'][int(raw[i,:len(r['labels'])].argmax())]==r['moves'][r['base']]
                data.append(dict(ep=r['ep'],key=r['id'],base=r['base'],x=x,
                            y=table[r['ep'],r['id']][1],paid=r['paid'],stock=obs['resources']['rerolls'],
                            band=r['band'],skip=alt=='skip'))
        print(file.stem,len(data),round(time.time()-t,2),flush=True)
    assert len(data)+sum(dropped.values())==len(table)
    assert len({(r['ep'],r['key']) for r in data})==len(data)
    out.mkdir(exist_ok=True,parents=True)
    T.save(out/'data.json',dict(source=spec,formula=T.digest(Path(R.__file__)),fields=list(R.FIELDS),
                                excluded=dropped,reps=plan['reps'],rows=data))
    print('done',len(data),dropped,round(time.time()-t,2),flush=True)

if __name__=='__main__':collect(T.ROOT,T.DEFAULT,OUT)

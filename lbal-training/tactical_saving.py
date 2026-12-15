"""Cross-rent experiment on the LAST reroll. Four interventions, no changes to live play."""
import tactical_bank as T
import tactical_fork as F
from pure_relations import GROW
from collections import defaultdict,Counter
import torch, random, json, pickle, numpy as np
import multiprocessing as mp
import argparse, time,traceback
from pathlib import Path

ARMS=('now','decline','reserve','search')
def sample(root,shards):
    groups=defaultdict(list)
    for r in F.rows_in(root,shards):
        if r['kind']!='roll' or r['band']!='ordinary' or r['resources']['rerolls']!=1:continue
        # Two complete rent periods before landlord combat.
        if not 5<=r['paid']<=10:continue
        env,attrs=pickle.loads(r['state'])
        o=env.observe();c=o['decision_context']['offer_constraint']
        if o['decision_context']['offer_source']!='normal' or c.get('forced_rarity') or c.get('forced_group'):continue
        syms=Counter(x['type'] for x in o['symbols'])
        needs={k:sum(syms[x] for x in GROW[k]) for k in ('archaeologist','diver') if not syms[k]}
        wanted=[k for k,x in needs.items() if x>=2]
        if not wanted or any(card['type'] in wanted for card in o['cards']):continue
        groups[r['ep']].append(dict(r,wanted=wanted,needs=needs,**{}))
    rng=random.Random(18034)
    # Prioritize the exact disputed choice. Limit to one start per game.
    rows=[]
    for ep in sorted(groups):
        sw=[r for r in groups[ep] if r['base']]
        r=rng.choice(sw or groups[ep])
        r['original']=r['moves']
        r['moves']=list(ARMS)
        rows.append(r)
    rng.shuffle(rows)
    return rows

@torch.inference_mode()
def decide(pol,sts,device):
    b=T.tensor_batch(pol.enc,sts,device,compact_actions=True)
    out=pol.model(b,encoder_dtype=torch.float16 if device=='cuda' else None,compact_attributes=True)
    z=out['logits']
    ix=T.greedy_actions(pol.model,z,b)
    keep=z.masked_fill(b['action_kinds']==pol.enc.action_kinds['reroll'],-torch.inf).argmax(-1)
    return list(zip(ix.tolist(),keep.tolist(),out['values'][:,0].clamp(0,1).tolist()))

def intervene(a,r,arm,choice,hold):
    o=a.obs;source=o['decision_context']['offer_source']
    targets=a.targets
    seen=any(c['type'] in targets and c['selectable'] for c in o['cards'])
    a.stats['offer']|=int(seen)
    if o['rent_paid']==r['paid'] and arm in ('reserve','search') and choice=='reroll' and o['resources']['rerolls']<=1:
        choice=hold
    if o['rent_paid']==r['paid']+1 and source=='post_rent' and not a.first:
        a.first=True
        a.stats.update(post_token=int('reroll' in o['actions']),post_seen=int(seen))
        if arm=='search' and 'reroll' in o['actions']:
            # Diagnostic only. Deliberately aggressive, even when other good choices exist.
            choice=hold if seen else 'reroll'
        a.stats['post_roll']=int(choice=='reroll')
        a.after_post=choice=='reroll'
    elif a.after_post and source=='reroll':
        a.stats['post_hit']=int(seen);a.after_post=False
    if choice.startswith('pick:') and T.name_of(o,choice) in targets:a.stats['taken']=1
    if choice=='reroll' and o['rent_paid']==r['paid']:a.stats['pre_spent']+=1
    return choice

def worker(c,cfg,width):
    try:
        torch.set_num_threads(1)
        pool=[T.Actor(i,cfg) for i in range(width)]
        while True:
            packet=c.recv()
            if packet is None:return
            rows,reps=packet
            jobs=[(k,j,t) for t in reps for j in range(len(ARMS)) for k in range(len(rows))]
            done=[];active=[];ans=[]
            while True:
                todo=[];sts=[]
                for (a,key,labels),(i,h,v) in zip(active,ans,strict=True):
                    r=rows[key[0]]
                    if a.obs['rent_paid']>=r['paid']+2:
                        a.stats.update(rent1=1,rent2=1,value=v,bank=a.obs['resources']['rerolls'])
                        done.append((*key,a.stats));pool.append(a)
                    else:
                        move=intervene(a,r,ARMS[key[1]],labels[i],labels[h])
                        todo.append((a,key,move))
                while jobs and pool:
                    key=jobs.pop();a=pool.pop();k,j,t=key
                    r=rows[k];F.restart(a,r,t)
                    a.targets=r['wanted'];a.first=False;a.after_post=False
                    a.stats=dict(offer=0,taken=0,pre_spent=int(j==0),post_token=0,post_seen=0,post_roll=0,post_hit=0)
                    todo.append((a,key,r['original'][int(j==0)]))
                if not todo:break
                active=[]
                for a,key,move in todo:
                    T.advance(a,move)
                    if a.obs['terminal']:
                        a.stats.update(rent1=int(a.obs['rent_paid']>rows[key[0]]['paid']),rent2=0,value=float(a.obs['won']),bank=a.obs['resources']['rerolls'])
                        done.append((*key,a.stats));pool.append(a)
                    else:
                        st=T.encode(a)
                        active.append((a,key,st['action_labels']))
                        sts.append(st)
                if sts:
                    c.send(('batch',sts));ans=c.recv()
                else:ans=[]
            assert len(done)==len(rows)*len(reps)*4
            c.send(('end',done))
    except BaseException:c.send(('error',traceback.format_exc()))
    finally:c.close()

def report(records):
    result={}
    for subset,selected in [('all',records),('model_spends',[x for x in records if x['base']]),('model_keeps',[x for x in records if not x['base']])]:
        if not selected:continue
        out={'games':len(selected)}
        for arm in ARMS:
            out[arm]={k:float(np.mean([r[arm][k] for r in selected])) for k in selected[0][arm]}
        for alt,ref in [('decline','now'),('reserve','now'),('search','reserve'),('reserve','decline')]:
            changes={}
            for metric in ('rent1','rent2','taken','value','post_hit'):
                v=np.asarray([r[alt][metric]-r[ref][metric] for r in selected])
                changes[metric]=[float(v.mean()),float(1.96*v.std()/np.sqrt(len(v)))]
            out[alt+'-'+ref]=changes
        result[subset]=out
    return result

def run(args):
    root=args.root;d=root/args.name;d.mkdir(exist_ok=True)
    spec=json.loads((root/'bank.json').read_text())
    assert T.digest(args.checkpoint)==spec['checkpoint'] and T.environment_fingerprint()==spec['env']
    rows=sample(root,args.shards)[:args.limit]
    print('eligible',len(rows),Counter((x['base'],x['paid']) for x in rows),flush=True)
    plan=dict(reps=args.reps,first=args.start,device=args.device,chunk=args.chunk,bank=spec,
              states=[[r['ep'],r['id'],r['wanted']] for r in rows])
    if (d/'plan.json').exists():assert json.loads((d/'plan.json').read_text())==plan
    T.save(d/'plan.json',plan)
    pol=T.Policy(args.checkpoint,spec['native']);pol.model.to(args.device)
    ctx=mp.get_context('spawn');pool=[];started=time.time();records=[];n=0
    try:
        for i in range(args.workers):
            p,c=ctx.Pipe()
            proc=ctx.Process(target=worker,args=(c,pol.config,args.width),daemon=True)
            proc.start();c.close();pool.append((proc,p))
        for first in range(0,len(rows),args.chunk):
            path=d/f'probe-{first:04d}.pkl'
            part=rows[first:first+args.chunk];reps=range(args.start,args.start+args.reps)
            if not path.exists():
                out,dec=F.evaluate(pool,pol,args.device,part,reps,decide)
                n+=dec;T.save(path,out)
            else:out=pickle.loads(path.read_bytes())
            table={(i,j,r):data for i,j,r,data in out}
            for i,rootrow in enumerate(part):
                rec={k:rootrow[k] for k in ('ep','id','wanted','needs','paid','base','coins','rent','left')}
                for j,arm in enumerate(ARMS):
                    rec[arm]={k:float(np.mean([table[i,j,t][k] for t in reps])) for k in table[i,j,reps[0]]}
                assert rec['reserve']['pre_spent']<=rec['search']['pre_spent']+1e-6
                records.append(rec)
            sec=time.time()-started
            progress=dict(games=len(records),total=len(rows),paths=len(records)*4*len(reps),seconds=round(sec),speed=round(n/sec))
            T.save(d/'records.json',records);T.save(d/'summary.json',report(records));T.save(d/'progress.json',progress)
            print(progress,flush=True)
    finally:
        for p,c in pool:
            if p.is_alive():
                try:c.send(None)
                except (EOFError,OSError):pass
            c.close()
        for p,c in pool:p.join(4)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=T.ROOT);p.add_argument('--checkpoint',type=Path,default=T.DEFAULT)
    p.add_argument('--device',default='cuda');p.add_argument('--name',default='saving')
    for k,v in dict(shards=24,limit=400,workers=6,width=12,reps=6,start=1000,chunk=48).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

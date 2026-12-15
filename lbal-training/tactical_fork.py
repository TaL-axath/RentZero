"""Frozen-policy counterfactuals. CPU environment workers, one batched inference device."""
import tactical_bank as T
from pathlib import Path
import time,json,random,multiprocessing as mp,traceback,argparse,pickle,hashlib
import numpy as np
import torch

def rows_in(root,shards):
    return [r for i in range(shards) for r in pickle.loads((root/f'bank-{i:04d}.pkl').read_bytes())]

def restart(a,r,rep):
    # Identical streams at a branch point, not an assumption of identical later draws.
    seed=int.from_bytes(hashlib.blake2b(f"t1/{r['seed']}/{r['id']}/{rep}".encode(),digest_size=8).digest(),'little')
    T.restore(a,r,seed)

def worker(pipe,cfg,width,horizon):
    try:
        torch.set_num_threads(1)
        free=[T.Actor(i,cfg) for i in range(width)]
        while True:
            packet=pipe.recv()
            if packet is None:return
            rows,reps=packet
            jobs=[(i,j,rep) for rep in reps for j in range(3) for i,r in enumerate(rows) if j<len(r['moves'])]
            jobs.reverse()
            active=[];done=[];ans=[]
            while True:
                live=[];states=[];ends=[]
                for (a,job,labels,ended),(index,v) in zip(active,ans,strict=True):
                    if ended:
                        done.append((*job,*a.outcome,float(v)));free.append(a)
                    else:live.append((a,job,labels[index]))
                while free and jobs:
                    job=jobs.pop();i,j,rep=job
                    a=free.pop();r=rows[i]
                    restart(a,r,rep)
                    a.hist=[]
                    a.start_hp=a.obs['boss']['hp']
                    a.n0=a.action_count
                    live.append((a,job,r['moves'][j]))
                if not live:break
                active=[]
                for a,job,action in live:
                    r=rows[job[0]]
                    while True:
                        prev=a.obs
                        a._step(action)
                        o=a.obs
                        boss=prev['boss']['active']
                        passed=o['rent_paid']>prev['rent_paid']
                        if passed or o['terminal']:
                            if boss:
                                coverage=1.-max(0,o['boss']['hp'])/max(a.start_hp,1)
                                ok=bool(o['won'])
                            else:
                                ok=passed or bool(o['won'])
                                coverage=float(ok)+o['coins']/max(1,prev['rent'] or 1)
                                if not ok:coverage=min(1.,coverage)
                            a.hist.append((int(ok),round(coverage,6),o['coins'],o['spins']-r['spins']))
                            a.start_hp=o['boss']['hp']
                        if o['terminal'] or len(o['actions'])>1:break
                        action=o['actions'][0]
                    end=len(a.hist)>=horizon
                    if end or o['terminal']:
                        a.outcome=(a.hist,a.action_count-a.n0,o['resources']['removals'],o['resources']['rerolls'],int(o['terminal']))
                        if o['terminal']:
                            done.append((*job,*a.outcome,float(o['won'])));free.append(a)
                            continue
                    st=T.encode(a);states.append(st)
                    active.append((a,job,st['action_labels'],end))
                if states:
                    pipe.send(('batch',states));ans=pipe.recv()
                else:ans=[]
            assert len(free)==width and len(done)==sum(len(r['moves']) for r in rows)*len(reps)
            pipe.send(('end',done))
    except BaseException:
        pipe.send(('error',traceback.format_exc()))
    finally:pipe.close()

@torch.inference_mode()
def choose(policy,states,device):
    b=T.tensor_batch(policy.enc,states,device,compact_actions=True)
    out=policy.model(b,encoder_dtype=torch.float16 if device=='cuda' else None,compact_attributes=True)
    ids=T.greedy_actions(policy.model,out['logits'],b)
    v=out['values'][:,0].clamp(0,1)
    return list(zip(ids.tolist(),v.tolist()))

def evaluate(pool,policy,device,rows,reps,decide=choose):
    active=[]
    for i,(p,c) in enumerate(pool):
        sub=rows[i::len(pool)]
        if sub:
            c.send((sub,reps));active.append((i,p,c))
    result=[];decisions=0
    while active:
        states=[];todo=[]
        for i,p,c in active:
            if not c.poll(120):raise TimeoutError((i,p.exitcode))
            what,x=c.recv()
            if what=='error':raise RuntimeError(x)
            if what=='end':
                result.extend([(k*len(pool)+i,*tail) for k,*tail in x])
            else:
                todo.append((i,p,c,len(states),len(x)));states.extend(x)
        if not states:break
        decisions+=len(states)
        ans=decide(policy,states,device)
        for i,p,c,first,n in todo:c.send(ans[first:first+n])
        active=[(i,p,c) for i,p,c,_,_ in todo]
    assert len(result)==sum(len(r['moves']) for r in rows)*len(reps)
    return sorted(result),decisions

def run(args):
    started=time.time()
    root=args.root
    spec=json.loads((root/'bank.json').read_text())
    assert T.digest(args.checkpoint)==spec['checkpoint'] and T.environment_fingerprint()==spec['env']
    branch=root/args.name;branch.mkdir(exist_ok=True)
    rows=rows_in(root,args.shards)
    if args.select:
        wanted=set(tuple(k) for k in json.loads(args.select.read_text()))
        rows=[r for r in rows if (r['ep'],r['id']) in wanted]
        assert len(wanted)==len(rows)
    random.Random(382).shuffle(rows)
    if args.limit:rows=rows[:args.limit]
    reps=range(args.start,args.start+args.reps)
    assert rows and args.reps>0 and args.horizon>=1
    config=dict(bank=spec,device=args.device,horizon=args.horizon,reps=list(reps),chunk=args.chunk,
                episodes=[[r['ep'],r['id'],r['moves']] for r in rows])
    meta=branch/'plan.json'
    if meta.exists() and json.loads(meta.read_text())!=config:raise ValueError('Incompatible job')
    T.save(meta,config)
    pol=T.Policy(args.checkpoint,spec['native'])
    pol.model.to(args.device)
    ctx=mp.get_context('spawn')
    pool=[];completed=0;n=0;new=0
    try:
        for i in range(args.workers):
            p,c=ctx.Pipe();proc=ctx.Process(target=worker,args=(c,pol.config,args.width,args.horizon),daemon=True)
            proc.start();c.close();pool.append((proc,p))
        for first in range(0,len(rows),args.chunk):
            path=branch/f'fork-{first:06d}.pkl'
            part=rows[first:first+args.chunk]
            if not path.exists():
                out,dec=evaluate(pool,pol,args.device,part,reps)
                T.save(path,out);n+=dec;new+=len(out)
            completed+=len(part)
            seconds=time.time()-started
            status=dict(states=completed,total=len(rows),new_paths=new,seconds=round(seconds,1),inferences=n,speed=round(n/seconds,2))
            T.save(branch/'progress.json',status)
            print(status,flush=True)
    finally:
        for p,c in pool:
            if p.is_alive():
                try:c.send(None)
                except (EOFError,OSError):pass
            c.close()
        for p,c in pool:p.join(4)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=T.ROOT)
    parser.add_argument('--checkpoint',type=Path,default=T.DEFAULT)
    parser.add_argument('--name',default='rent1')
    parser.add_argument('--select',type=Path)
    parser.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    for key,val in dict(shards=24,workers=10,width=12,chunk=240,start=0,reps=6,horizon=1,limit=0).items():
        parser.add_argument('--'+key,type=int,default=val)
    run(parser.parse_args())

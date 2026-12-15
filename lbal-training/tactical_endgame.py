"""Paired full-game follow-up. Fresh future RNGs, no bootstrapping or shaped rewards."""
import tactical_bank as T
import tactical_fork as F
from tactical_saving import sample,decide,intervene
from pathlib import Path
import time,traceback,pickle,json,argparse,multiprocessing as mp
import torch,numpy as np

def worker(c,cfg,width):
    try:
        torch.set_num_threads(1)
        pool=[T.Actor(i,cfg) for i in range(width)]
        while True:
            packet=c.recv()
            if packet is None:return
            rows,reps=packet
            jobs=[(k,j,t) for t in reps for j in [0,1] for k in range(len(rows))]
            done=[];active=[];ans=[]
            while True:
                todo=[];sts=[]
                for (a,key,labels),(i,h,v) in zip(active,ans,strict=True):
                    r=rows[key[0]]
                    choice=labels[i]
                    if a.obs['rent_paid']<r['paid']+2:
                        choice=intervene(a,r,r['moves'][key[1]],choice,labels[h])
                    todo.append((a,key,choice))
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
                        o=a.obs;r=rows[key[0]]
                        a.stats.update(won=int(o['won']),boss=int(a.boss_seen),rent2=int(o['rent_paid']>=r['paid']+2),
                                       actions=a.action_count-r['id'])
                        done.append((*key,a.stats));pool.append(a)
                    else:
                        st=T.encode(a)
                        active.append((a,key,st['action_labels']))
                        sts.append(st)
                if sts:
                    c.send(('batch',sts));ans=c.recv()
                else:ans=[]
            assert len(done)==len(rows)*len(reps)*2
            c.send(('end',done))
    except BaseException:c.send(('error',traceback.format_exc()))
    finally:c.close()

def summary(records):
    s={}
    for subset,data in [('all',records),('model_spends',[r for r in records if r['base']]),('no_refill',[r for r in records if r['paid']%2])]:
        if not data:continue
        result={'games':len(data)}
        for k in ['won','rent2','taken','post_token','post_roll','boss','offer']:
            vals=np.asarray([[r[arm][k] for arm in ('now','reserve')] for r in data])
            d=vals[:,1]-vals[:,0]
            result[k]=dict(now=float(vals[:,0].mean()),reserve=float(vals[:,1].mean()),delta=float(d.mean()),
                           half95=float(1.96*d.std()/np.sqrt(max(1,len(d)-1))))
        s[subset]=result
    return s

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=T.ROOT);p.add_argument('--checkpoint',type=Path,default=T.DEFAULT)
    p.add_argument('--name',default='cash-covered')
    for k,v in dict(workers=8,width=12,reps=8,start=9000,chunk=32).items():p.add_argument('--'+k,type=int,default=v)
    args=p.parse_args();root=args.root
    d=root/args.name;d.mkdir(exist_ok=True)
    spec=json.loads((root/'bank.json').read_text())
    assert T.digest(args.checkpoint)==spec['checkpoint'] and T.environment_fingerprint()==spec['env']
    study=json.loads((root/'saving/plan.json').read_text())
    assert args.start>=study['first']+study['reps']
    eligible={(e,i) for e,i,_ in study['states']}
    rows=[dict(r,moves=['now','reserve']) for r in sample(root,24)
          if (r['ep'],r['id']) in eligible and r['coins']>=r['rent']]
    plan=dict(reps=args.reps,first=args.start,chunk=args.chunk,bank=spec,states=[[r['ep'],r['id']] for r in rows])
    if (d/'plan.json').exists():assert json.loads((d/'plan.json').read_text())==plan
    T.save(d/'plan.json',plan)
    print('eligible',len(rows),'branches',2*len(rows)*args.reps,flush=True)
    pol=T.Policy(args.checkpoint,spec['native']);pol.model.to('cuda')
    ctx=mp.get_context('spawn');pool=[];started=time.time();records=[];n=0
    try:
        for i in range(args.workers):
            pipe,c=ctx.Pipe()
            proc=ctx.Process(target=worker,args=(c,pol.config,args.width),daemon=True)
            proc.start();c.close();pool.append((proc,pipe))
        for first in range(0,len(rows),args.chunk):
            path=d/f'pair-{first:04d}.pkl'
            part=rows[first:first+args.chunk];reps=range(args.start,args.start+args.reps)
            if not path.exists():
                out,dec=F.evaluate(pool,pol,'cuda',part,reps,decide)
                n+=dec;T.save(path,out)
            else:out=pickle.loads(path.read_bytes())
            table={(i,j,r):data for i,j,r,data in out}
            for i,x in enumerate(part):
                rec={k:x[k] for k in ('ep','id','wanted','needs','paid','base','coins','rent','left')}
                for j,arm in enumerate(x['moves']):
                    rec[arm]={k:float(np.mean([table[i,j,t][k] for t in reps])) for k in table[i,j,reps[0]]}
                records.append(rec)
            sec=time.time()-started
            progress=dict(games=len(records),total=len(rows),paths=len(records)*2*len(reps),seconds=round(sec),speed=round(n/sec))
            T.save(d/'records.json',records);T.save(d/'summary.json',summary(records));T.save(d/'progress.json',progress)
            print(progress,flush=True)
    finally:
        for proc,c in pool:
            if proc.is_alive():
                try:c.send(None)
                except (EOFError,OSError):pass
            c.close()
        for proc,c in pool:proc.join(4)

if __name__=='__main__':main()

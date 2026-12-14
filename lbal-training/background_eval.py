"""Durable CPU evaluator for fixed F20 snapshots. Only the evaluator writes its own files."""
import argparse, hashlib, json, os, time, traceback, sys, subprocess, random
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache

def read(p,default=None):
    try:return json.loads(p.read_text(encoding='utf8'))
    except FileNotFoundError:return default

def write(path,data):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf8')
    for i in range(20):
        try:os.replace(tmp,path);return
        except PermissionError:time.sleep(.1)
    os.replace(tmp,path)

def init():
    if os.name=='nt':
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)

@lru_cache(maxsize=1)
def load(path,digest):
    import torch
    from training_model import StateEncoder,PolicyValueNet
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Snapshot changed')
    blob=torch.load(path,map_location='cpu',weights_only=True)
    cfg=blob['config'];enc=StateEncoder()
    if blob['schema_sha256']!=enc.fingerprint:raise ValueError('Wrong encoder')
    model=PolicyValueNet(enc,cfg['model'])
    model.load_state_dict(blob['model'])
    return model,enc,cfg

def cpu_eval_config(cfg,offset,n):
    if not Path(__file__).with_name('native-hotspots-manifest.json').exists():
        cfg=dict(cfg,native_hotspots=False)
    size=cfg.get('background_eval_batch_size',12)
    if type(size) is not int or size<1:
        raise ValueError('background_eval_batch_size must be a positive integer')
    return dict(cfg,device='cpu',eval_seed_base=cfg['eval_seed_base']+offset,
                eval_episodes_per_floor=n,eval_floors=[20],eval_batch_size=min(size,n),
                eval_compact=cfg.get('background_eval_compact',False),state_curriculum=None)

def shard(path,digest,offset,n,options=None):
    from train import evaluate
    from evaluation_selection import SelectionActor
    model,enc,cfg=load(path,digest)
    c=cpu_eval_config(dict(cfg,**(options or {})),offset,n)
    episodes=[]
    orig=SelectionActor.step
    def record(self,*a,**kw):
        row=orig(self,*a,**kw)
        if row['done']:episodes.append(row['episode'])
        return row
    SelectionActor.step=record
    try:r=evaluate(model,enc,c,'cpu')[0]
    finally:SelectionActor.step=orig
    return dict(offset=offset,sha256=digest,episodes=episodes,selection=r['symbol_selection'])

def aggregate(parts,blob,digest):
    from train import wilson
    from evaluation_selection import SymbolSelection,board_report
    cfg=blob['config'];audit=SymbolSelection();episodes=[]
    for p in sorted(parts,key=lambda x:x['offset']):
        if p['offset']!=len(episodes) or p['sha256']!=digest:raise ValueError('Invalid shard')
        episodes.extend(p['episodes']);s=p['selection'];audit.actions.update(s['actions'])
        for band,counts in s.get('by_size',{}).items():audit.by_size[band].update(counts)
        for group in s['by_rarity'].values():
            for row in group:
                audit.counts[row['symbol']].update({k:v for k,v in row.items() if type(v)==int})
    n=len(episodes);seeds=[e['seed'] for e in episodes]
    expected=set()
    for i in range(n):
        rng=random.Random(cfg['eval_seed_base']+200000+i);rng.random()
        expected.add(cfg['eval_environment_seed_offset']+rng.randrange(500000000))
    if len(expected)!=n or expected!=set(seeds):raise ValueError('Seed coverage mismatch')
    wins=sum(e['won'] for e in episodes);entered=sum(e['boss_entered'] for e in episodes)
    extra={'draft_by_size':dict(audit.by_size)}
    if cfg['model'].get('action_rent'):
        from rent_audit import combine
        extra['rent_audit']=combine(episodes)
    return dict(**extra,type='eval',floor=20,update=blob['update'],steps=blob['steps'],wins=wins,episodes=n,
        checkpoint_sha256=digest,win_rate=wins/n,confidence95=wilson(wins,n),boss_entry_rate=entered/n,
        boss_win_rate=wins/entered if entered else None,mean_rent_paid=sum(e['rent_paid'] for e in episodes)/n,
        rent_survival=[sum(e['rent_paid']>=r for e in episodes)/n for r in range(1,13)],
        seed_base=cfg['eval_seed_base'],environment_seed_offset=cfg['eval_environment_seed_offset'],
        seeds=seeds,policy='greedy',unlocked=True,origin='normal',symbol_selection=audit.report(),
        board_specialist=cfg.get('board_specialist'),board_by_item=board_report(episodes),
        essence_timing=cfg['model'].get('essence_timing'),
        removal_timing=cfg['model'].get('removal_timing'),removal_by_size=board_report(episodes,'removal_by_size'),
        time=datetime.now(timezone.utc).isoformat(),background=True,economic_dim=cfg['model'].get('economic_dim',0))

def evaluate_snapshot(run,path,pool):
    import torch
    base=run/'background';digest=hashlib.sha256(path.read_bytes()).hexdigest()
    b=torch.load(path,map_location='cpu',weights_only=True);u=b['update']
    if path.name!=f'eval-u{u}.pt' or b['config'].get('no_mining'):raise ValueError('Wrong snapshot')
    job=base/f'u{u}';job.mkdir(exist_ok=True)
    # Freeze the evaluation plan on admission, including for pre-switch snapshots.
    cfg=b['config']
    plan=read(job/'plan.json')
    if plan is None:
        plan=dict(total=cfg.get('background_eval_episodes',1500),
                  batch=cfg.get('background_eval_batch_size',12),
                  compact=cfg.get('background_eval_compact',False))
        write(job/'plan.json',plan)
    total=plan['total']
    if type(total) is not int or total<500 or total%25:raise ValueError('Expected at least 500 episodes in groups of 25')
    options=dict(background_eval_batch_size=plan['batch'],background_eval_compact=plan['compact'])
    parts={};start=time.monotonic()
    for i in range(0,total,25):
        prior=read(job/f'{i}.json')
        if prior and prior['sha256']==digest and prior['offset']==i and len(prior['episodes'])==25:parts[i]=prior
    previous=len(parts)*25
    def progress():
        done=len(parts)*25;wins=sum(e['won'] for x in parts.values() for e in x['episodes'])
        elapsed=time.monotonic()-start
        eta=round((total-done)*elapsed/(done-previous)) if done>previous else None
        write(base/'progress.json',dict(pid=os.getpid(),state='running',update=u,done=done,**plan,wins=wins,
            eta=eta,updated=time.time(),core_wins=sum(e['won'] for i,x in parts.items() if i<500 for e in x['episodes']) if all(i in parts for i in range(0,500,25)) else None))
    progress()
    todo={pool.submit(shard,path,digest,i,25,options):i for i in range(0,total,25) if i not in parts}
    for f in as_completed(todo):
        i=todo[f];parts[i]=f.result();write(job/f'{i}.json',parts[i]);progress()
    core=aggregate([p for i,p in parts.items() if i<500],b,digest)
    full=aggregate(list(parts.values()),b,digest)
    if full['episodes']!=total or core['episodes']!=500:raise ValueError('Incomplete evaluation')
    full['evaluation_plan']=plan
    best=read(base/'best.json',{})
    if 'expanded' in best:
        best['expanded_by_size']={**best.get('expanded_by_size',{}),str(best['expanded']['episodes']):best['expanded']}
    best['expanded']=best.get('expanded_by_size',{}).get(str(total),{})
    for key,result,filename in [('core',core,'best.pt'),('expanded',full,f'best-{total}.pt')]:
        if key=='core' and 'core' not in best and (run/'best.pt').exists():
            old=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
            best[key]=dict(update=old['update'],win_rate=old['best_score'],episodes=500)
        if result['win_rate']>best.get(key,{}).get('win_rate',-1):
            tmp=run/(filename+'.partial')
            torch.save(dict(b,best_score=result['win_rate'],best_score_episodes=result['episodes']),tmp)
            os.replace(tmp,run/filename)
            best[key]=dict(update=u,win_rate=result['win_rate'],episodes=result['episodes'],sha256=digest)
        suffix=f'-{total}' if key=='expanded' else ''
        audit=run/f'symbol-selection-u{u}-f20{suffix}.json'
        if suffix or not audit.exists():
            write(audit,dict(update=u,floor=20,wins=result['wins'],episodes=result['episodes'],economic_dim=result['economic_dim'],**result['symbol_selection']))
    best.setdefault('expanded_by_size',{})[str(total)]=best['expanded']
    write(base/'best.json',best)
    write(job/'episodes.json',[e for i in sorted(parts) for e in parts[i]['episodes']])
    write(job/'core.json',core);write(job/'full.json',full)
    write(base/'progress.json',dict(pid=os.getpid(),state='idle',update=u,done=total,**plan,wins=full['wins'],core_wins=core['wins'],updated=time.time()))

def serve(run,workers):
    base=run/'background';base.mkdir(exist_ok=True)
    lock=(base/'worker.lock').open('a+b')
    if os.name=='nt':
        import msvcrt
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(base/'pid.json',dict(pid=os.getpid(),workers=workers))
    while True:
        try:
            with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
                while True:
                    jobs=sorted((p for p in run.glob('eval-u*.pt') if not (base/p.stem[5:]/'full.json').exists()),key=lambda p:int(p.stem[6:]))
                    if jobs:evaluate_snapshot(run,jobs[0],pool)
                    elif read(run/'status.json',{}).get('state')=='completed' or (base/'STOP').exists():return
                    else:time.sleep(4)
        except Exception as exc:
            traceback.print_exc()
            write(base/'progress.json',dict(state='retry',error=str(exc),updated=time.time()))
            time.sleep(30)

def ensure_worker(run,workers):
    # The OS releases this lock on exit, including unclean exits.
    base=run/'background';base.mkdir(exist_ok=True)
    with (base/'worker.lock').open('a+b') as f:
        try:
            if os.name=='nt':
                import msvcrt
                f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:return
    try:launch(run,workers)
    except OSError:traceback.print_exc()

def launch(run,workers):
    base=run/'background';base.mkdir(exist_ok=True)
    with (base/'worker.log').open('a') as log:
        return subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),str(run.resolve()),str(workers)],
            stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))

if __name__=='__main__':
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    serve(Path(sys.argv[1]).resolve(),int(sys.argv[2]))

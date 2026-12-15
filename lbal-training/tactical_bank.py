"""Offline F20 tactical drills. Only deserialize locally generated data from a trusted run."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import sys,time,random,json,pickle,hashlib,argparse
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import torch
import numpy as np
from training_workers import Actor,compact
from training_model import PolicyValueNet,StateEncoder,tensor_batch
from removal_policy import greedy_actions
from exploration_states import environment_fingerprint

PLAN=dict(floors=[20],weights=[1])
FIELDS=('game_seed','action_count','rerolls','removals','boss_seen','item_toggles','item_uses','control_toggles')
DEFAULT=Path('runs/f20-stable-u10200-20261215/eval-u10200.pt')
ROOT=Path('runs/tactical-10200-v1')
def save(path,x):
    part=path.with_suffix('.part')
    part.write_bytes(pickle.dumps(x,protocol=5) if path.suffix=='.pkl' else json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2).encode())
    part.replace(path)

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class Policy:
    def __init__(self,path,native=True):
        torch.set_num_threads(1)
        ck=torch.load(path,map_location='cpu',weights_only=True)
        self.enc=StateEncoder()
        self.config=dict(ck['config'],device='cpu',native_hotspots=native,
                         state_curriculum=None,environment_seed_offset=72000000000)
        assert not self.config.get('disable_item_toggles') and not self.config.get('no_mining')
        assert self.enc.fingerprint==ck['schema_sha256']
        self.model=PolicyValueNet(self.enc,self.config['model']).eval().requires_grad_(False)
        self.model.load_state_dict(ck['model'])
    @torch.inference_mode()
    def infer(self,states,details=False):
        batch=tensor_batch(self.enc,states,'cpu',compact_actions=True)
        out=self.model(batch)
        logits=out['logits']
        idx=greedy_actions(self.model,logits,batch).tolist()
        if not details:return idx
        return idx,logits.numpy(),out['values'][:,0].numpy()

def encode(a):return compact(a.encoder,a.obs)
def advance(a,action):
    """Never auto-reset on a terminal transition. Preserve extra item/board decisions."""
    while True:
        a._step(action)
        if a.obs['terminal'] or len(a.obs['actions'])!=1:return
        action=a.obs['actions'][0]

def snapshot(a):
    return pickle.dumps((a.env,{k:getattr(a,k) for k in FIELDS}),protocol=5)

def restore(a,row,seed=None):
    a.env,attrs=pickle.loads(row['state'])
    vars(a).update(attrs)
    a.board_events=[]
    assert a.env.run.rng is a.env.run.boss.rng
    if seed is not None:a.env.run.rng.seed(seed)
    a.obs=a.env.observe()
    a._filter_controls()
    assert a.obs['actions']==row['labels'] and a.obs['spins']==row['spins']
    return a

def candidates(obs,labels,logits,chosen,rng):
    if 'reroll' in labels:
        alt=max((i for i,x in enumerate(labels) if x!='reroll'),key=logits.__getitem__)
        return 'roll',[labels[alt],'reroll']
    if 'spin' not in labels or (chosen!='spin' and not chosen.startswith('remove:')):return None
    ids=sorted((i for i,s in enumerate(labels) if s.startswith('remove:')),key=logits.__getitem__,reverse=True)
    if not ids:return None
    top=labels[ids[0]]
    syms=obs['symbols']
    def key(s):return syms[int(s.split(':')[1])]
    # Balance high-scoring alternatives, recent additions and broad coverage.
    others=[labels[i] for i in ids if key(labels[i])!=key(top)]
    moves=['spin',top]
    if others:
        last='remove:'+str(len(syms)-1)
        draw=rng.random()
        moves.append(others[0] if draw<.45 else last if draw<.70 and last in others else rng.choice(others))
    return 'remove',moves

def name_of(o,s):
    if s.startswith('remove:'):return o['symbols'][int(s[7:])]['type']
    if s.startswith('pick:'):return o['cards'][int(s[5:])]['type']
    return s

def retain(a,st,logits,index,value):
    o=a.obs;labels=st['action_labels'];chosen=labels[index]
    pair=candidates(o,labels,logits,chosen,a.probe_rng)
    if not pair:return
    kind,moves=pair
    assert chosen in moves and o['actions']==list(labels)
    n=len(o['symbols'])
    source=o['decision_context']['offer_source']
    band=('special' if source=='post_rent' else 'repeat' if source=='reroll' else 'ordinary') if kind=='roll' else ('under' if n<20 else 'full' if n==20 else 'over')
    # Per-episode reservoirs. Never condition on future wins, income or RNG.
    key=(kind,band,moves.index(chosen))
    cap=2 if band in ('ordinary','over','under') else 1
    a.seen[key]+=1
    slot=a.probe_rng.randrange(a.seen[key]) if a.seen[key]>cap else a.seen[key]-1
    if slot>=cap:return
    row=dict(ep=a.ep,seed=a.game_seed,id=a.action_count,kind=kind,band=band,labels=list(labels),
             base=moves.index(chosen),moves=moves,names=[name_of(o,s) for s in moves],size=n,
             coins=o['coins'],rent=o['rent'],paid=o['rent_paid'],left=o['spins_left'],spins=o['spins'],
             resources=o['resources'].copy(),value=float(value),state=snapshot(a))
    # Verify control masks, offers, item counters, legal moves and isolation before keeping.
    if not a.checked:
        b=restore(Actor(7,a.config),row,7367)
        assert b.obs==o
        restart=restore(Actor(8,a.config),row)
        twin=restore(Actor(9,a.config),row)
        advance(restart,chosen);advance(twin,chosen)
        assert restart.obs==twin.obs and a.obs==o and a.env.run is not restart.env.run
        a.checked=True
    a.kept[key,slot]=row

def init(path,native):
    global policy
    policy=Policy(path,native)

def collect(job):
    path,first,count,seed=job
    if path.exists():return json.loads(path.with_suffix('.json').read_text())
    active=[]
    for ep in range(first,first+count):
        a=Actor(seed+ep,policy.config)
        a.ep=ep;a.probe_rng=random.Random(774872+ep);a.checked=False;a.kept={};a.seen=Counter()
        active.append((a,a.reset(PLAN)['state']))
    rows=[];episodes=[];seen=Counter()
    while active:
        ids,ls,vs=policy.infer([s for a,s in active],True)
        nxt=[]
        for (a,s),i,z,v in zip(active,ids,ls,vs):
            retain(a,s,z,i,v)
            advance(a,s['action_labels'][i])
            if a.obs['terminal']:
                rows.extend(a.kept.values())
                seen.update({str(k):v for k,v in a.seen.items()})
                episodes.append(dict(ep=a.ep,seed=a.game_seed,won=a.obs['won'],rent=a.obs['rent_paid'],decisions=a.action_count))
            else:nxt.append((a,encode(a)))
        active=nxt
    rows.sort(key=lambda x:(x['ep'],x['id']))
    summary=dict(n=len(rows),episodes=episodes,groups=dict(Counter(r['band'] for r in rows)),seen=seen)
    save(path.with_suffix('.json'),summary)
    save(path,rows)
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--checkpoint',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--shards',type=int,default=24)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--seed',type=int,default=67310012)
    p.add_argument('--pure',action='store_true')
    a=p.parse_args()
    start=time.time()
    root=a.root;root.mkdir(parents=True,exist_ok=True)
    path=root/'bank.json'
    spec=dict(checkpoint=digest(a.checkpoint),env=environment_fingerprint(),seed=a.seed,batch=a.batch,native=not a.pure,version=1)
    if path.exists() and json.loads(path.read_text())!=spec:raise ValueError('Use a new directory')
    save(path,spec)
    todo=[(root/f'bank-{j:04d}.pkl',j*a.batch,a.batch,a.seed) for j in range(a.shards)]
    games=[];groups=Counter()
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(a.checkpoint,not a.pure)) as pool:
        for f in as_completed([pool.submit(collect,t) for t in todo]):
            result=f.result()
            groups.update(result['groups']);games.extend(result['episodes'])
            assert len(set(r['seed'] for r in games))==len(games)
            report=dict(games=len(games),won=sum(g['won'] for g in games),states=sum(groups.values()),groups=groups,seconds=round(time.time()-start,1))
            save(root/'collection.json',report);print(report,flush=True)

if __name__=='__main__':main()

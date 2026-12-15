"""Independent paired F20 games. Interventions are offline only, no checkpoint substitution."""
import tactical_bank as T
from tactical_fit import Expert
from tactical_inputs import Inputs
from pure_relations import GROW
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from pathlib import Path
import torch, numpy as np
import argparse,json,random,os,time

ARMS=('original','remove','roll')

def init(path,root,variant):
    global policy,expert,inputs
    torch.set_num_threads(1)
    spec=json.loads((root/'bank.json').read_text())
    assert T.digest(path)==spec['checkpoint'] and T.environment_fingerprint()==spec['env']
    policy=T.Policy(path,spec['native'])
    policy.config['environment_seed_offset']=79000000000
    inputs=Inputs(policy);expert={}
    for task in ARMS[1:]:
        ck=torch.load(root/variant/(task+'.pt'),map_location='cpu',weights_only=True)
        assert ck['source']==spec and ck['task']==task
        nets=[]
        for d in ck['models']:
            m=Expert(len(d['mu']));m.load_state_dict(d);nets.append(m.eval())
        expert[task]=nets

@torch.inference_mode()
def proposal(a,labels,b,out,z,i,original,*,with_cash=False):
    if a.obs['rent_paid']>=12:return None
    if 'reroll' in labels:
        task='roll'
        options=[max((j for j,m in enumerate(labels) if m!='reroll'),key=lambda j:float(out['logits'][i,j])),labels.index('reroll')]
    elif 'spin' in labels and (original=='spin' or original.startswith('remove:')):
        task='remove'
        ranked=sorted((j for j,m in enumerate(labels) if m.startswith('remove:')),key=lambda j:float(out['logits'][i,j]),reverse=True)
        if not ranked:return None
        def sym(j):return a.obs['symbols'][int(labels[j][7:])]
        options=[labels.index('spin'),ranked[0]]
        alt=next((j for j in ranked[1:] if sym(j)!=sym(ranked[0])),None)
        if alt is not None:options.append(alt)
    else:return None
    x=torch.from_numpy(inputs.pair(a.obs,labels,options,b,out,z,i))
    y=torch.stack([net(x) for net in expert[task]]).mean(0)
    q=np.r_[0.,y.numpy()@np.array([.25,.25,.50])]
    j=int(q.argmax())
    prior=options.index(labels.index(original))
    if with_cash:
        cash=np.r_[0.,y[:,1].numpy()]
        best=int(cash.argmax())
        return (labels[options[j]] if q[j]-q[prior]>.01 else original,
                labels[options[best]] if cash[best]-cash[prior]>.01 else original)
    if q[j]-q[prior]>.01:return (task,labels[options[j]])
    return None

def record(o,action):
    ctx=o['decision_context'];src=ctx['offer_source']
    if ctx['offer_kind']!='symbols' or o['rent_paid']>=12:return None
    syms=Counter(s['type'] for s in o['symbols'])
    need=[k for k in ('archaeologist','diver') if not syms[k] and sum(syms[x] for x in GROW[k])>=2]
    return dict(paid=o['rent_paid'],source=src,token=o['resources']['rerolls'],ok='reroll' in o['actions'],
                rolls=action=='reroll',can_pay=o['coins']>=o['rent'],needs=need,
                offered=any(c['type'] in need for c in o['cards']),forced=ctx['offer_constraint'].get('forced_rarity',[]))

def play(job):
    path,seeds=job
    if path.exists():return json.loads(path.read_text())
    lanes=[];results={};clean={}
    for seed in seeds:
        a=T.Actor(seed,policy.config);s=a.reset(T.PLAN)['state']
        lanes.append((a,s,seed,ARMS))
        results[seed]=dict(seed=a.game_seed,changes={},stats={},rolls=[],actions=[])
    while lanes:
        chosen,b,out,z=inputs.infer([s for a,s,seed,arms in lanes])
        nxt=[]
        for i,(a,s,seed,arms) in enumerate(lanes):
            rec=results[seed]
            labels=s['action_labels'];action=labels[chosen[i]]
            if 'original' in arms:
                row=record(a.obs,action)
                if row:rec['rolls'].append(row)
            override=None
            if ('remove' in arms and 'spin' in labels) or ('roll' in arms and 'reroll' in labels):
                override=proposal(a,labels,b,out,z,i,action)
            todo=[(a,arms,action)]
            if override and override[0] in arms:
                arm,new=override
                rec['changes'][arm]=rec['changes'].get(arm,0)+1
                rec['actions'].append([arm,a.obs['rent_paid'],len(a.obs['symbols']),T.name_of(a.obs,action),T.name_of(a.obs,new)])
                if len(arms)==1:todo=[(a,arms,new)]
                else:
                    # Split at the first intervention, preserving the precise pre-action stream.
                    clone=T.restore(T.Actor(seed,policy.config),dict(state=T.snapshot(a),labels=labels,spins=a.obs['spins']))
                    assert clone.obs==a.obs
                    todo=[(a,tuple(k for k in arms if k!=arm),action),(clone,(arm,),new)]
            for actor,roles,act in todo:
                T.advance(actor,act)
                if actor.obs['terminal']:
                    for arm in roles:
                        rec['stats'][arm]=dict(won=int(actor.obs['won']),paid=actor.obs['rent_paid'],boss=int(actor.boss_seen),
                                              rolls=actor.rerolls,removals=actor.removals)
                else:nxt.append((actor,T.encode(actor),seed,roles))
        lanes=nxt
    data=list(results.values())
    assert all(set(r['stats'])==set(ARMS) for r in data)
    T.save(path,data);return data

def report(data):
    assert len({r['seed'] for r in data})==len(data)
    report={'games':len(data)}
    y=np.asarray([r['stats']['original']['won'] for r in data])
    for arm in ARMS:
        z=np.asarray([r['stats'][arm]['won'] for r in data]);diff=z-y
        report[arm]=dict(wins=int(z.sum()),entered=sum(r['stats'][arm]['boss'] for r in data),
                         changed_games=sum(arm in r['changes'] for r in data),moves=sum(r['changes'].get(arm,0) for r in data),
                         gain=int((diff>0).sum()),loss=int((diff<0).sum()),
                         pp=float(diff.mean()*100),half95_pp=196*float(diff.std())/np.sqrt(max(1,len(y)-1)))
    all_rows=[x for r in data for x in r['rolls']]
    normal=[x for x in all_rows if x['source']=='normal' and not x['forced'] and x['ok'] and x['token']==1 and 5<=x['paid']<=10]
    post=[x for x in all_rows if x['source']=='post_rent' and 6<=x['paid']<=11]
    def stats(rows):
        return dict(n=len(rows),spent=sum(x['rolls'] for x in rows),available=sum(x['ok'] for x in rows))
    report['original_offers']={key:stats(rows) for key,rows in dict(
        normal=normal,normal_need=[x for x in normal if x['needs'] and not x['offered']],
        normal_secure=[x for x in normal if x['needs'] and not x['offered'] and x['can_pay']],
        normal_short=[x for x in normal if x['needs'] and not x['offered'] and not x['can_pay']],
        post=post,post_need=[x for x in post if x['needs'] and not x['offered']],
        post_no_refill=[x for x in post if not x['paid']%2],post_refill=[x for x in post if x['paid']%2]).items()}
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=T.ROOT)
    p.add_argument('--checkpoint',type=Path,default=T.DEFAULT)
    p.add_argument('--variant',default='experts');p.add_argument('--name',default='matches')
    for k,v in dict(workers=9,batch=16,shards=24,seed=8563900).items():p.add_argument('--'+k,type=int,default=v)
    args=p.parse_args();root=args.root;d=root/args.name;d.mkdir(exist_ok=True)
    spec=dict(version=1,seed=args.seed,batch=args.batch,policy=T.digest(args.checkpoint),
              experts={task:T.digest(root/args.variant/(task+'.pt')) for task in ARMS[1:]})
    if (d/'plan.json').exists():assert spec==json.loads((d/'plan.json').read_text())
    T.save(d/'plan.json',spec)
    start=time.time();data=[]
    jobs=[(d/f'match-{j:04d}.json',range(args.seed+j*args.batch,args.seed+(j+1)*args.batch)) for j in range(args.shards)]
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(args.checkpoint,root,args.variant)) as pool:
        for f in as_completed([pool.submit(play,job) for job in jobs]):
            data+=f.result()
            info=report(data);T.save(d/'summary.json',info)
            progress=dict(games=len(data),total=args.batch*args.shards,seconds=round(time.time()-start))
            T.save(d/'progress.json',progress);print(progress,flush=True)

if __name__=='__main__':main()

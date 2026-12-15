"""Follow a newly appended symbol until the next spin and audit spending triggers."""
import tactical_bank as T
from tactical_inputs import Inputs
from collections import Counter
import random,json,sys

def main():
    d=T.ROOT/'removal-ablation'
    source=[g for f in sorted(d.glob('games-*.json')) for g in json.loads(f.read_text())]
    desired={g['seed']:Counter(tuple(x[:3]) for x in g['deletions']['original'] if x[3]) for g in source}
    assert len(desired)==384
    records=[]
    if '--retry-missing' in sys.argv:
        records=json.loads((d/'replay.json').read_text())['found']
        for r in records:
            key=r['paid'],r['removed_at_size'],r['symbol']
            desired[r['seed']][key]-=1
            assert desired[r['seed']][key]>=0
    pol=T.Policy(T.DEFAULT)
    pol.config['environment_seed_offset']=79000000000
    inputs=Inputs(pol)
    actors=[]
    ref=json.loads((T.ROOT/'matches'/'plan.json').read_text())
    for k in range(ref['seed'],ref['seed']+len(desired)):
        rng=random.Random(k);rng.random()
        expect=79000000000+rng.randrange(500000000)
        if not sum(desired[expect].values()):continue
        a=T.Actor(k,pol.config);st=a.reset(T.PLAN)['state']
        assert a.game_seed==expect
        actors.append((a,st,None))
    while actors:
        ix,b,out,z=inputs.infer([s for a,s,h in actors])
        nxt=[]
        for i,(a,state,hist) in enumerate(actors):
            obs=a.obs;ids=state['action_labels'];act=ids[ix[i]]
            n=len(obs['symbols']);sym=T.name_of(obs,act)
            p=float(out['logits'][i].softmax(0)[ix[i]])
            sym_pick=act.startswith('pick:') and obs['decision_context']['offer_kind']=='symbols'
            if sym_pick:
                skip_cash=None
                if 'skip' in ids:
                    other=T.restore(T.Actor(7,pol.config),dict(state=T.snapshot(a),labels=ids,spins=obs['spins']))
                    other._step('skip')
                    skip_cash=other.obs['coins']-obs['coins']
            # Keep instant coin/token effects separate from forced spins and rent payments.
            a._step(act)
            instant=a.obs
            while not a.obs['terminal'] and len(a.obs['actions'])==1:
                a._step(a.obs['actions'][0])
            fresh=a.obs
            if hist is not None and act.startswith('remove:'):
                index=int(act[7:])
                if index==hist['index']:
                    key=(obs['rent_paid'],n,sym)
                    if desired[a.game_seed][key]>0 and sym==hist['symbol']:
                        hist.update(remove_prob=p,removed_at_size=n,paid=key[0],removed_coins=instant['coins']-obs['coins'],
                                    token_cost=obs['resources']['removals']-instant['resources']['removals'],
                                    gray=any(t['type'] in ('gray_pepper','gray_pepper_essence') and not t['disabled'] for t in obs['items']))
                        records.append(hist)
                        desired[a.game_seed][key]-=1
                    hist=None
                else:hist['index']-=int(index<hist['index'])
            if fresh['spins']!=obs['spins']:hist=None
            elif sym_pick:
                hist=None
                if len(fresh['symbols'])==n+1 and fresh['symbols'][:-1]==obs['symbols'] and fresh['symbols'][-1]['type']==sym:
                    hist=dict(seed=a.game_seed,index=n,symbol=sym,pick_prob=p,skip_coins=skip_cash,
                              picked_coins=instant['coins']-obs['coins'],between=[])
            elif hist is not None:hist['between'].append(act)
            if not fresh['terminal'] and sum(desired[a.game_seed].values()):
                nxt.append((a,T.encode(a),hist))
        actors=nxt
    inputs.close()
    missing=[[seed,k,v] for seed,keys in desired.items() for k,v in keys.items() if v]
    T.save(d/'replay.json',dict(found=records,unmatched=missing))
    print('found',len(records),'not reproduced',missing)
    print(Counter((r['token_cost'],r['removed_coins'],r['gray']) for r in records))
    for r in records:
        print(r['symbol'],r['paid'],r['removed_at_size'],r['token_cost'],r['picked_coins'],r['removed_coins'],r['skip_coins'],r['between'])
if __name__=='__main__':main()

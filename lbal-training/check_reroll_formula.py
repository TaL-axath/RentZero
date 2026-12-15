"""Regression checks for the fitted scalar reroll policies and their paired games."""
import json,math,hashlib
from pathlib import Path
from collections import Counter
import reroll_formula as R

ROOT=Path('runs/reroll-linear-v1')
def read(path):return json.loads(path.read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def math_checks():
    sizes=(43,55,38,9)
    for paid,k in [(5,0),(6,1),(9,2),(10,3)]:
        fixed=tuple(R.rent_guarantees(paid))
        unc,rare,p=R.odds(paid,1.,3,fixed,sizes,(0,0,2,0))
        assert abs(1-math.comb(36,k)/math.comb(38,k)-p)<1e-10
        assert rare==k/3 and unc==1
    assert R.odds(6,3.,3,(),sizes,(0,0,2,0))[2]>R.odds(6,1.,3,(),sizes,(0,0,2,0))[2]
    assert R.odds(6,1.,3,('rare',)*3,sizes,(0,0,0,0))[2]==0
    labels=['pick:0','pick:1','pick:2','skip','reroll']
    c=dict(offer_kind='symbols',offer_constraint={},symbol_count=3,unlocked=True,token_costs={'reroll':1},rarity_multiplier=1.)
    o=dict(symbols=[dict(type='pearl')]*2,items=[],persistent={},rent_paid=5,resources={'rerolls':1},
           boss={'active':False},actions=labels,decision_context=c,floor=20)
    assert {'archaeologist','diver'}<=R.wanted(o['symbols'],[])
    assert 'archaeologist' not in R.wanted(o['symbols']+[dict(type='archaeologist')],[])
    assert R.eligible(o)
    assert not R.eligible(dict(o,actions=labels[:3]+['reroll']))
    assert not R.eligible(dict(o,boss=dict(active=True)))
    assert not R.eligible(dict(o,decision_context=dict(c,offer_constraint={'forced_group':'passed'})))
    assert not R.eligible(dict(o,rent_paid=12))
    z=[1.,3.,2.,4.,5.]
    alt,x=R.terms(o,labels,z,.9)
    assert alt=='skip'
    # Renumber and reorder the three cards. No timing feature may use their slots.
    assert R.terms(o,labels,[2.,1.,3.,4.,5.],.9)[1]==x
    multi=R.terms(dict(o,resources={'rerolls':2}),labels,z,.9)[1]
    assert multi[3]>x[3] and multi[-1]>x[-1]
    assert R.terms(dict(o,rent_paid=6),labels,z,.9)[1][4]==1
    assert x[4]==0
    assert R.terms(o,labels,z,0.)[1][-1]==0
    m=read(ROOT/'fit.json')
    assert m['formula']==sha(R.__file__) and m['dataset']==sha(ROOT/'data.json')
    assert m['models']['formula']['params']['weights'][0]==0
    for model in m['models'].values():
        params=model['params']
        assert all(a>=0 for a in params['weights'])
        assert R.score(params,multi)>=R.score(params,x)
        assert R.score(params,x)>=R.score(params,R.terms(o,labels,[1.,30.,2.,4.,5.],.9)[1])
    print('Probability, demand, legal scope, stock, refill and slot checks passed')

def verify(d):
    plan=read(d/'plan.json');prog=read(d/'progress.json');stat=read(d/'summary.json')
    assert prog['complete'] and prog['games']==prog['total']==stat['n']
    assert plan['fit']==sha(ROOT/'fit.json')
    rows=[r for f in sorted(d.glob('games-*.json')) for r in read(f)]
    seeds={r['seed'] for r in rows}
    assert len(rows)==len(seeds)==stat['n']
    run=Path('runs/f20-pressure-u10983-20261215/background')
    for file in run.glob('u*/full.json'):
        assert not seeds.intersection(read(file)['seeds'])
    for file in Path('runs/token-math-u10983-v1').glob('games-*.json'):
        assert not seeds.intersection(r['seed'] for r in read(file))
    for k in plan['arms']:
        r=stat[k]
        assert sum(game['stats'][k]['won'] for game in rows)==r['wins']
        assert r['wins']-stat['original']['wins']==r['vs_original']['gain']-r['vs_original']['loss']
        assert r['wins']-stat['hand']['wins']==r['vs_hand']['gain']-r['vs_hand']['loss']
        for game in rows:
            c=game['counts'][k]
            if k!='hand':assert not c.get('exception_changes')
            if not (c.get('extra') or c.get('held')):
                assert game['stats'][k]==game['stats']['original']
            assert c.get('rare',0)<=game['stats'][k]['rolls']
        assert r['rolls']==sum(game['stats'][k]['rolls'] for game in rows)
    print('Verified',stat['n'],'paired seeds and all result totals')

if __name__=='__main__':
    math_checks()
    d=ROOT/'eval-u11000'
    if (d/'progress.json').exists() and read(d/'progress.json')['complete']:verify(d)

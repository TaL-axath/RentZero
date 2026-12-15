"""Observable, single-pass reroll score. Does not call a policy or touch an RNG."""
import math
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lbal-env'))
from pure_draft import RARITIES,rent_guarantees
from pure_floors import floor_rules
from pure_probabilities import symbol_pools,symbol_offer_distribution
from pure_relations import GROW,BUFF,ALL

VERSION='reroll-linear-v1'
# Terms use a sign convention in which a positive weight favours spending.
FIELDS=('policy_margin','offer_weakness','rent_risk','spare_stock','refill',
        'uncommon_plus','rare_plus','target_now','reserve_rare','reserve_target')
# Only include specific relationships. A generic arrow affecting every symbol
# cannot by itself tell us which inventories have a demand for a new engine.
LINKS={k:GROW.get(k,frozenset())|BUFF.get(k,frozenset())
       for k in sorted(set(GROW)|set(BUFF)) if BUFF.get(k)!=ALL}

def wanted(symbols,items):
    owned=Counter(s['type'] for s in symbols)
    dark=any(i['type']=='dark_humor' and not i['disabled'] for i in items)
    result=set()
    for k,partners in LINKS.items():
        if owned[k]:continue
        if dark and k=='comedian':
            from pure_relations import group
            partners=partners|group('darkhumor')
        if sum(owned[x] for x in partners)>=2:result.add(k)
    return result

@lru_cache(maxsize=4096)
def odds(paid,luck,count,forced,sizes,hits,or_better=False):
    """Return expected non-common / rare+ shares and P(any eligible new engine)."""
    pools={r:range(n) for r,n in zip(RARITIES,sizes,strict=True)}
    d=symbol_offer_distribution(rent_paid=paid,multiplier=luck,count=count,pools=pools,
           forced=dict(forced_rarity=forced,or_better=or_better))
    p=0.
    for row in d['count_distribution']:
        miss=1.
        for n,t,k in zip(sizes,hits,row['counts'],strict=True):
            if k and t:
                miss*=math.comb(n-t,k)/math.comb(n,k)
        p+=row['probability']*(1-miss)
    return sum(d['expected_counts'][1:])/count,sum(d['expected_counts'][2:])/count,min(1.,p)

def eligible(o):
    ctx=o['decision_context']
    return ('reroll' in o['actions'] and 'skip' in o['actions'] and o['rent_paid']<12
            and not o['boss']['active'] and ctx['offer_kind']=='symbols'
            and not ctx['offer_constraint'].get('forced_group')
            and any(x.startswith('pick:') for x in o['actions']))

def terms(o,labels,logits,rent_prob):
    """The caller checks eligibility first. Return (best hold action, features)."""
    ctx=o['decision_context']
    assert list(labels)==o['actions']
    alt=max((j for j,x in enumerate(labels) if x!='reroll'),key=logits.__getitem__)
    best_pick=max(float(logits[j]) for j,x in enumerate(labels) if x.startswith('pick:'))
    weak=math.tanh((float(logits[labels.index('skip')])-best_pick)/4)
    prior=math.tanh((float(logits[labels.index('reroll')])-float(logits[alt]))/4)
    paid=o['rent_paid'];n=ctx['symbol_count']
    pools=symbol_pools(o['symbols'],o['items'],o['persistent'],ctx['unlocked'])
    focus=wanted(o['symbols'],o['items'])
    sizes=tuple(len(pools[r]) for r in RARITIES)
    hits=tuple(sum(t in focus for t in pools[r]) if r in ('rare','very_rare') else 0 for r in RARITIES)
    current=tuple(ctx['offer_constraint'].get('forced_rarity',()))
    unc,rare,hit=odds(paid,ctx['rarity_multiplier'],n,current,sizes,hits)
    cost=ctx['token_costs']['reroll']
    stock=o['resources']['rerolls'];uses=stock//cost
    assert uses>=1 and 0<=rent_prob<=1
    # Baseline luck next rent, no intervening pickups or queue changes. The
    # initial free offer can roll up, while a reroll keeps exact fixed slots.
    future=tuple(rent_guarantees(paid+1)[:n])
    _,next_rare,next_hit=odds(paid+1,1.,n,future,sizes,hits)
    _,_,free_hit=odds(paid+1,1.,n,future,sizes,hits,True)
    gift=floor_rules(o['floor'])['assistance'][0] if paid+1>=3 and (paid+1)%2 else 0
    bank=(stock+gift)//cost
    # Marginal chance that just this token will find a missing target after
    # the free offer and all the other available rerolls fail.
    extra=next_hit*(1-free_hit)*(1-next_hit)**(bank-1)
    return labels[alt],(prior,weak,1-rent_prob,1-1/uses,bank-uses,unc,rare,hit,
                        -rent_prob*next_rare/bank,-rent_prob*extra)

def score(model,x):
    if model['version']!=VERSION or tuple(model['fields'])!=FIELDS:raise ValueError('Reroll formula mismatch')
    return model['bias']+sum(v*w for v,w in zip(x,model['weights'],strict=True))

"""Exact rarity-count distribution for a fresh symbol offer, without RNG calls.

Includes shuffled forced slots, saturation, empty pools, no duplicate symbols,
and the native fixed-rarity fallback. Does not predict particular future cards.
"""
from collections import defaultdict
from itertools import permutations
from pure_draft import RARITIES, SYMBOL_CHANCES, symbol_rarity_overrides
from pure_items import CATALOG, Item


def symbol_pools(symbols,items,persistent,unlocked):
    overrides=symbol_rarity_overrides([Item.parse(i) for i in items],persistent)
    owned={s['type'] if isinstance(s,dict) else s.type for s in symbols}
    excluded=({'highlander'} if 'highlander' in owned else set())|({'essence_capsule'} if not unlocked else set())
    return {r:sorted(t for t,row in CATALOG['symbols'].items() if overrides.get(t,row['rarity'])==r and t not in excluded) for r in RARITIES}


def symbol_offer_distribution(*,rent_paid,multiplier=1,forced=None,count=3,pools=None):
    if not 0<=count<=3:raise ValueError('Symbol offer count must be 0..3')
    if multiplier<0:raise ValueError('Negative luck')
    forced=forced or {};fixed=list(forced.get('forced_rarity',[]))
    if any(r not in RARITIES for r in fixed):raise ValueError('Unknown forced rarity')
    if len(fixed)>3:raise ValueError('Too many forced slots')
    pools=pools if pools is not None else symbol_pools([],[],{},True)
    sizes=tuple(len(pools[r]) for r in RARITIES)
    uncommon,rare,very_rare=[x*multiplier for x in SYMBOL_CHANCES[min(rent_paid,6)]]
    thresholds=(very_rare,very_rare+rare,very_rare+rare+uncommon)
    edges=sorted({0.0,1.0,*[max(0.0,min(1.0,t)) for t in thresholds]})
    orders=sorted(set(permutations(fixed))) if fixed else [()]
    slots=[[0.0]*4 for _ in range(count)];joint=defaultdict(float)
    for order in orders:
        states={(sizes,(0,0,0,0)):1/len(orders)}
        for index in range(count):
            following=defaultdict(float)
            for (remaining,counts),weight in states.items():
                outcomes=defaultdict(float)
                if index<len(order) and not forced.get('or_better',False):
                    rarity=RARITIES.index(order[index])
                    while rarity>0 and not remaining[rarity]:rarity-=1
                    outcomes[rarity]=1.0
                else:
                    for lower,upper in zip(edges,edges[1:]):
                        x=(lower+upper)/2
                        rarity=3 if x<thresholds[0] and remaining[3] else 2 if x<thresholds[1] and remaining[2] else 1 if x<thresholds[2] and remaining[1] else 0
                        if index<len(order) and forced.get('or_better',False):rarity=max(rarity,RARITIES.index(order[index]))
                        outcomes[rarity]+=upper-lower
                for rarity,probability in outcomes.items():
                    rest=list(remaining);drawn=list(counts)
                    if rest[rarity]:rest[rarity]-=1
                    else:rarity=0  # native symbol fallback: coin
                    drawn[rarity]+=1;mass=weight*probability
                    slots[index][rarity]+=mass
                    following[tuple(rest),tuple(drawn)]+=mass
            states=following
        for (_,counts),mass in states.items():joint[counts]+=mass
    return dict(rarities=list(RARITIES),pool_sizes=list(sizes),slot_probabilities=slots,
                expected_counts=[sum(c[i]*p for c,p in joint.items()) for i in range(4)],
                at_least_one=[sum(p for c,p in joint.items() if c[i]>0) for i in range(4)],
                count_distribution=[dict(counts=list(c),probability=p) for c,p in sorted(joint.items())])


def draft_features(obs):
    """Only observable state is accepted; no environment or random generator."""
    context=obs['decision_context']
    pools=symbol_pools(obs['symbols'],obs['items'],obs['persistent'],context['unlocked'])
    args=dict(rent_paid=obs['rent_paid'],multiplier=context['rarity_multiplier'],count=context['symbol_count'],pools=pools)
    result=dict(pools=pools,ordinary=symbol_offer_distribution(**args))
    if context['offer_kind']=='symbols':
        constraint=context['offer_constraint']
        # Distribution of a fresh offer with these constraints, NOT a posterior
        # over the already visible candidates or their hidden random rolls.
        result['current_rule']=symbol_offer_distribution(**args,forced=constraint)
        result['reroll']=symbol_offer_distribution(**args,forced=dict(forced_rarity=constraint.get('forced_rarity',[])))
    return result

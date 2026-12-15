"""Check offline token decisions and replay one shard without branch sharing."""
import token_math as M
from token_math import T
from pathlib import Path
import json,math
from pure_probabilities import symbol_offer_distribution,symbol_pools
from pure_draft import rent_guarantees

def check():
    assert M.rare_slots(6,1.,3,('rare','uncommon','uncommon'))==1
    assert abs(M.rare_slots(6,1.,3,())-.06)<1e-9
    c=dict(offer_constraint={},token_costs={'reroll':1},symbol_count=3,rarity_multiplier=1)
    obs=dict(decision_context=c,resources=dict(rerolls=1),rent_paid=6,boss=dict(active=False))
    assert not M.spend_roll(obs)
    c['offer_constraint']=dict(forced_rarity=rent_guarantees(6),or_better=True)
    assert M.spend_roll(obs)
    labels=['pick:0','skip','reroll']
    s=dict(action_labels=labels)
    moves=M.decide(obs,s,[2,1,3],2,M.ARMS)
    assert 'math_roll' in moves['pick:0'] and 'original' in moves['reroll']
    moves=M.decide(obs,s,[1,2,3],2,M.ARMS)
    assert 'math_roll' in moves['reroll'] and 'no_roll' in moves['skip']
    # Below capacity, a direct positive earner costs income to discard. Above capacity,
    # discarding that same symbol can add expected income through higher coverage.
    obs.update(rent=100,spins_left=4,coins=50,persistent={},items=[],cards=[],actions=['spin','remove:0'])
    c['offer_kind']=None
    for size in [19,20,21]:
        obs['symbols']=[dict(type='coin')]+[dict(type='diamond')]*(size-1)
        assert bool(M.spend_remove(obs,{},1))==(size>20)
    print('Token math decisions OK')

def target_chance(paid,post_rent,targets=('archaeologist','diver')):
    """Probability of at least one of the named rare symbols on a standard reroll."""
    pools=symbol_pools([],[],{},True)
    assert set(targets)<=set(pools['rare'])
    n=len(pools['rare']);t=len(set(targets))
    dist=symbol_offer_distribution(rent_paid=paid,pools=pools,
         forced={'forced_rarity':rent_guarantees(paid) if post_rent else []})
    return sum(x['probability']*(1-math.comb(n-t,x['counts'][2])/math.comb(n,x['counts'][2]))
               for x in dist['count_distribution'])

def replay(root):
    plan=json.loads((root/'plan.json').read_text())
    expected=json.loads((root/'games-0000.json').read_text())
    path=Path('runs/f20-stable-u10200-20261215/paused-u10983.pt')
    assert T.digest(path)==plan['policy'] and plan['environment']==T.environment_fingerprint()
    M.init(path,plan['offset'])
    active=[]
    for seed,ref in enumerate(expected,start=plan['seed']):
        a=T.Actor(seed,M.policy.config)
        s=a.reset(T.PLAN)['state']
        assert a.game_seed==ref['seed']
        active.append((a,s,ref['stats']['original']))
    while active:
        ids=M.policy.infer([s for a,s,ref in active])
        following=[]
        for (a,s,ref),j in zip(active,ids):
            T.advance(a,s['action_labels'][j])
            o=a.obs
            if o['terminal']:
                assert ref==dict(won=int(o['won']),paid=o['rent_paid'],boss=int(a.boss_seen),
                                 rolls=a.rerolls,removals=a.removals)
            else:following.append((a,T.encode(a),ref))
        active=following
    print(len(expected),'baseline episodes agree without branch sharing or compact attributes')

if __name__=='__main__':
    check()
    for paid,post in [(6,False),(5,True),(6,True),(9,True),(10,True)]:
        print(paid,post,format(target_chance(paid,post),'.4%'))
    replay(Path('runs/token-math-u10983-v1'))

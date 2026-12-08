"""Semantic encoder checks, draw-law checks, and whole-episode integration."""
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import random
from pure_encoding import StateEncoder,FIELDS
from pure_env import PureDecisionEnv
from pure_logic import Symbol
from pure_items import Item,CATALOG,SUPPORTED
from pure_draft import draw_offer,EXCLUDED_ITEMS
from pure_probabilities import symbol_offer_distribution,draft_features,symbol_pools,_distribution_template


def main():
    encoder=StateEncoder();env=PureDecisionEnv();checks=[]
    def expect_error(fn):
        try:fn()
        except (ValueError,KeyError):return
        raise AssertionError('Expected rejection')
    obs=env.reset(seed=7,unlocked=True);before=deepcopy(obs);rng=env.run.rng.getstate()
    reference=encoder.encode(obs);mutated=encoder.encode(obs)
    for token in mutated['tokens']:
        token['values'][:]=[123.0]*len(FIELDS)
        token['value_mask'][:]=[False]*len(FIELDS)
        token['attributes'].append(0)
    assert encoder.encode(obs)==reference
    changed=deepcopy(obs);changed['symbols'][0]['permanent_bonus']=77
    assert encoder.encode(changed)!=reference
    assert encoder.encode(obs)==reference
    checks.append('Static encoding templates remain detached and dynamic values are not cached')
    # All distribution inputs must participate in the bounded cache key.
    for rent_paid in (0,6,9):
        for multiplier in (0,1,100):
            for count in (0,1,3):
                for minimum in (False,True):
                    sizes=(2,0,1,0);fixed=('rare','common')
                    pools={r:list(range(n)) for r,n in zip(('common','uncommon','rare','very_rare'),sizes)}
                    kwargs=dict(rent_paid=rent_paid,multiplier=multiplier,count=count,pools=pools,forced=dict(forced_rarity=list(fixed),or_better=minimum))
                    cached=symbol_offer_distribution(**kwargs)
                    expected=_distribution_template.__wrapped__(min(rent_paid,6),multiplier,fixed,minimum,count,sizes)
                    assert cached==expected
                    cached['expected_counts'][0]=-1
                    if cached['slot_probabilities']:cached['slot_probabilities'][0][0]=-1
                    cached['count_distribution'][0]['counts'][0]=-1
                    assert symbol_offer_distribution(**kwargs)==expected
    pools=symbol_pools([],[],{},True);original=deepcopy(pools)
    pools['common'].clear();assert symbol_pools([],[],{},True)==original
    assert 'essence_capsule' not in sum(symbol_pools([],[],{},False).values(),[])
    checks.append('Bounded probability caches preserve all input variants and return detached results')
    first=encoder.encode(obs)
    assert obs==before and env.run.rng.getstate()==rng
    env.run.rng.seed(999);assert encoder.encode(env.observe())==first
    assert not any(k in json.dumps(first).lower() for k in ('rng_state','future_cards'))
    checks.append('Encoding is a pure function of observations; RNG state changes do not affect it')
    altered=env.observe();altered['decision_context']['boss_available'].clear();altered['decision_context']['token_costs']['reroll']=999
    assert env.run.boss.available and env.observe()['decision_context']['token_costs']['reroll']==1
    checks.append('New observation context is detached from mutable environment state')
    expected={1:[.68,.30,.015,.005],3:[.04,.90,.045,.015],5:[0,.90,.075,.025],10:[0,.80,.15,.05],50:[0,0,.75,.25]}
    for luck,probabilities in expected.items():
        d=symbol_offer_distribution(rent_paid=6,multiplier=luck)
        assert all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip(d['slot_probabilities'][0],probabilities))
        assert math.isclose(sum(x['probability'] for x in d['count_distribution']),1)
        assert math.isclose(sum(d['expected_counts']),3)
    checks.append('Known luck saturation examples, normalized joint distributions and expected counts')
    minimum=symbol_offer_distribution(rent_paid=6,forced=dict(forced_rarity=['rare']*3,or_better=True))
    fixed=symbol_offer_distribution(rent_paid=6,forced=dict(forced_rarity=['rare']*3))
    assert all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip(minimum['slot_probabilities'][0],[0,0,.995,.005]))
    assert fixed['slot_probabilities'][0]==[0,0,1.,0]
    empty=symbol_offer_distribution(rent_paid=6,count=0);assert empty['slot_probabilities']==[] and empty['expected_counts']==[0]*4
    tiny=symbol_offer_distribution(rent_paid=6,forced=dict(forced_rarity=['very_rare']*3),pools=dict(common=['coin'],uncommon=['pearl'],rare=[],very_rare=['diamond']))
    assert tiny['slot_probabilities']==[[0,0,0,1],[0,1,0,0],[1,0,0,0]]
    checks.append('Minimum versus exact rarity, zero-card offers and depleted-pool fallback')
    # Independently sample the existing production draw function. This verifies
    # shuffled mixed constraints and duplicate suppression, not just formulas.
    cases=[dict(multiplier=5,forced={}),dict(multiplier=3,forced=dict(forced_rarity=['rare','uncommon','uncommon'],or_better=True)),dict(multiplier=10,forced=dict(forced_rarity=['rare','uncommon']))]
    for spec in cases:
        analytic=symbol_offer_distribution(rent_paid=6,**spec);rng=random.Random(219);counts=[Counter() for _ in range(3)]
        samples=8000
        for _ in range(samples):
            cards=draw_offer(rng,rent_paid=6,unlocked=True,**spec)
            assert len(cards)==len(set(cards))
            for i,t in enumerate(cards):counts[i][CATALOG['symbols'][t]['rarity']]+=1
        for i in range(3):
            for j,r in enumerate(analytic['rarities']):assert abs(counts[i][r]/samples-analytic['slot_probabilities'][i][j])<.025
    checks.append('24,000 production draws match analytic slot probabilities within 2.5 percentage points')
    env.reset();env.run.rent_paid=6;env._queue_symbol(post_rent=True);env._next_offer();env.run.resources['rerolls']=2
    obs=env.observe();encoded=encoder.encode(obs);dist=encoded['draft_distributions']
    assert obs['decision_context']['offer_source']=='post_rent'
    assert dist['current_rule']['expected_counts'][3]>0 and dist['reroll']['expected_counts'][3]==0
    reroll=encoded['actions'][encoded['action_labels'].index('reroll')]
    assert encoded['tokens'][reroll['distribution']]['kind']==encoder.kinds['draw_distribution']
    env.step('reroll');assert env.observe()['decision_context']['offer_source']=='reroll'
    assert not env.observe()['decision_context']['offer_constraint'].get('or_better',False)
    checks.append('Post-rent source, retained fixed constraints, and reroll action reference its true draw law')
    env.reset();env.run.inventory=[Symbol('cat'),Symbol('cat',permanent_bonus=99)];env.run.resources['removals']=1
    encoded=encoder.encode(env.observe());a,b=[encoded['actions'][encoded['action_labels'].index(f'remove:{i}')] for i in range(2)]
    assert a['target']!=b['target'] and encoded['tokens'][a['target']]['values']!=encoded['tokens'][b['target']]['values']
    for i,label in enumerate(encoded['action_labels']):assert encoder.decode_action(encoded,i,env.revision)==label
    expect_error(lambda:encoder.decode_action(encoded,0,env.revision+1));expect_error(lambda:encoder.decode_action(encoded,-1))
    checks.append('Instance-sensitive removal targets, reversible action mapping and stale revision guard')
    env.reset();env.run.phase='choose_item';env.offer=dict(kind='items',cards=['credit_card','quiver','copycat'],constraint={})
    encoded=encoder.encode(env.observe());assert encoded['action_labels']==['pick:0','pick:1','pick:2','skip']
    assert sum(t['kind']==encoder.kinds['candidate'] for t in encoded['tokens'])==3
    checks.append('Formerly excluded candidates are visible and selectable')
    env.reset();env.run.items=[Item('void_party')];env.run.persistent['bonuses']=[dict(type='cat',bonus=7)]
    env.run.phase='choose_symbol';env.offer=dict(kind='symbols',cards=['cat','void_stone'],constraint={})
    encoded=encoder.encode(env.observe());candidates=[t for t in encoded['tokens'] if t['kind']==encoder.kinds['candidate']]
    assert candidates[0]['values'][FIELDS.index('permanent_bonus')]==math.log1p(7)
    assert encoder.ids['rarity:common'] in candidates[1]['attributes']
    checks.append('Candidate previews include permanent bonuses and current rarity overrides')
    env.reset();env.run.items=[Item(t) for t in sorted(SUPPORTED-EXCLUDED_ITEMS)];env.run.inventory=[Symbol(t) for t,row in CATALOG['symbols'].items() if row['rarity'] is not None]
    big=encoder.encode(env.observe());assert sum(t['kind']==encoder.kinds['symbol'] for t in big['tokens'])==145
    assert sum(t['kind']==encoder.kinds['item'] for t in big['tokens'])==226
    env.run.inventory=[Symbol('coin',permanent_bonus=i) for i in range(800)];large=encoder.encode(env.observe())
    env.run.phase='won';terminal=encoder.encode(env.observe());batch=encoder.batch([first,big,large,terminal])
    assert sum(batch['token_mask'][2])==len(large['tokens']) and sum(batch['action_mask'][3])==0
    assert len(batch['token_values'][0])==len(large['tokens'])
    expect_error(lambda:encoder.batch([dict(first,schema_sha256='wrong')]))
    checks.append('All eligible content encodes; variable batches retain 800 instances without truncation; terminal masks are empty')
    env.reset();base=encoder.encode(env.observe());env.forced.extend([dict(forced_rarity=['rare'])]);assert encoder.encode(env.observe())!=base
    obs=env.observe();obs['symbols'][0]['unknown_state']=1;expect_error(lambda:encoder.encode(obs))
    checks.append('Queued guarantees affect representation; unknown numeric state fails explicitly')
    env.reset();obs=env.observe();base=encoder.encode(obs)
    changes=[lambda o:o['symbols'][0].update(times_displayed=3),
             lambda o:o['items'].append(dict(type='quiver_essence',count=1,saved_value=2,disabled=False,destroy_counters=2)),
             lambda o:o['persistent']['bonuses'].append(dict(groups='gem',multiplier=2)),
             lambda o:o['decision_context']['recently_destroyed'].update(quiver_essence=2),
             lambda o:o['decision_context'].update(boss_counter=50),
             lambda o:o['decision_context']['pending_choices'].append(['symbols',dict(forced_rarity=['rare'],or_better=True)]),
             lambda o:o['boss']['queued'].append(dict(num=17,dynamic_icon='pool_ball'))]
    for change in changes:
        changed=deepcopy(obs);change(changed);assert encoder.encode(changed)!=base
    checks.append('Growth, essence charges, permanent effects, cooldowns, boss thresholds and queued events remain distinguishable')
    hidden_a=deepcopy(obs);hidden_a['boss']['queued']=[dict(num=17,dynamic_icon='pool_ball')]
    hidden_b=deepcopy(obs);hidden_b['boss']['queued']=[dict(num=8,dynamic_icon='cat')]
    assert encoder.encode(hidden_a)==encoder.encode(hidden_b)
    hidden_b['boss']['fine_print']=hidden_b['boss']['queued'];hidden_b['boss']['queued']=[]
    assert encoder.encode(hidden_a)!=encoder.encode(hidden_b)
    checks.append('Unrevealed random landlord contract identity is hidden until activation; only queue count is visible')
    frames=0;policy=random.Random(91)
    for floor in (1,10,20):
        obs=env.reset(seed=floor,floor=floor,unlocked=True)
        for _ in range(1500):
            e=encoder.encode(obs);frames+=1
            assert e['action_labels']==obs['actions']
            if obs['terminal']:break
            picks=[i for i,a in enumerate(e['action_labels']) if a.startswith('pick:')]
            index=policy.choice(picks) if picks else 0
            obs,*_=env.step(encoder.decode_action(e,index,obs['revision']))
        else:raise AssertionError('Episode failed to terminate')
    checks.append(f'Public actions round-trip through encoder across {frames} frames on floors 1, 10 and 20')
    report=dict(passed=len(checks),failed=0,checks=checks,schema_sha256=encoder.fingerprint,vocabulary=len(encoder.ids),numeric_features=len(FIELDS),token_kinds=len(encoder.kinds)-1,action_kinds=len(encoder.action_kinds)-1)
    Path(__file__).with_name('encoding-validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

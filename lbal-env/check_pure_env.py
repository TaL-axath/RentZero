"""Decision-loop and rarity-boundary checks; no Godot required."""
import json
import random
from pathlib import Path
from pure_env import PureDecisionEnv,_record_snapshot
from pure_draft import draw_offer, ForcedQueue
from pure_items import CATALOG, SUPPORTED
from pure_logic import BASE


def main():
    checks=[]
    from dataclasses import dataclass,asdict
    from pure_logic import Symbol
    from pure_items import Item
    for record in (Symbol('coin',permanent_multiplier=1.5),Item('horseshoe',count=2)):
        snapshot=_record_snapshot(record);assert snapshot==asdict(record)
        snapshot['type']='changed';assert record.type!='changed'
    @dataclass
    class NestedRecord:
        payload:list
    record=NestedRecord([{'values':[1]}]);snapshot=_record_snapshot(record)
    assert snapshot==asdict(record)
    snapshot['payload'][0]['values'].append(2);assert record.payload==[{'values':[1]}]
    checks.append('Fast scalar snapshots match asdict and nested fallback remains detached')
    env=PureDecisionEnv();obs=env.reset(19)
    while not obs['terminal']:
        obs,*_=env.step('skip' if obs['cards'] else 'spin')
    assert obs['coins']==21 and obs['spins']==5 and obs['phase']=='game_over'
    checks.append('initial five-spin skip trajectory')
    env.reset(2);env.run.resources.update(rerolls=2,removals=1)
    env.step('remove:1');assert len(env.run.inventory)==4 and env.run.spins==0 and env.run.resources['removals']==0
    env.step('spin');before=env.observe()
    for action,revision in [('spin',None),('reroll',-1)]:
        try:env.step(action,revision=revision)
        except ValueError:pass
        else:raise AssertionError('Invalid action accepted')
        assert env.observe()==before
    env.step('reroll');assert env.run.resources['rerolls']==1 and env.run.phase=='choose_symbol'
    checks.append('remove, reroll, illegal and stale actions')
    env.offer=dict(kind='symbols',cards=['coin','invalid_symbol','cat'],constraint={})
    obs=env.observe();assert obs['cards'][1]['blocked_reason']=='rule_not_implemented' and 'pick:1' not in obs['actions']
    env.offer=dict(kind='items',cards=['piggy_bank','quiver','credit_card'],constraint={})
    assert env.observe()['actions']==['pick:0','pick:1','pick:2','skip']
    env.step('pick:1');assert env.run.items[0].type=='quiver'
    checks.append('full candidates with explicit coverage and scope masks')
    env.reset(4,unlocked=True);env.run.coins=100000
    while env.run.rent_paid<3 or env.offer:
        obs=env.observe();env.step('skip' if env.offer else obs['actions'][0])
    assert env.run.resources==dict(rerolls=2,removals=2,essences=2)
    assert env.run.phase=='spin'
    checks.append('rent transition and third-rent assistance')
    env.run.phase='rent_due';env.step('pay_rent')
    assert env.offer['kind']=='items' and all(CATALOG['items'][t]['rarity']=='essence' for t in env.offer['cards'])
    env.step('skip');assert env.offer['kind']=='items'
    env.step('skip');assert env.offer['kind']=='symbols'
    env.step('skip');assert env.offer['kind']=='items'
    env.step('skip');assert env.run.phase=='spin'
    checks.append('saved essence tokens precede rent symbol and ordinary item offers')
    env.run.coins=0;env.pending.append(('items',{}));env._next_offer()
    env.step('skip');assert env.run.coins==1 and env.run.phase=='spin'
    checks.append('zero balance receives one coin after final item choice')
    def rarities(**kwargs):
        return [CATALOG['symbols'][t]['rarity'] for t in draw_offer(random.Random(3),**kwargs)]
    assert rarities(rent_paid=6,rolls=[.004,.019,.32])==['very_rare','rare','common']
    assert rarities(rent_paid=6,multiplier=5,rolls=[.024,.099,.99])==['very_rare','rare','uncommon']
    assert rarities(rent_paid=6,forced=dict(forced_rarity=['rare']*3,or_better=True),rolls=[0,.5,.9])==['very_rare','rare','rare']
    assert rarities(rent_paid=6,forced=dict(forced_rarity=['common']*3),rolls=[0,0,0])==['common']*3
    checks.append('rarity thresholds, luck scaling and exact/minimum guarantees')
    queue=ForcedQueue();queue.extend([dict(forced_rarity=['rare'],or_better=True),dict(forced_rarity=['common']*3,or_better=False)])
    assert queue.take()==dict(forced_rarity=['rare','common','common'],or_better=True)
    assert queue.take()==dict(forced_rarity=['common'],or_better=False)
    env.reset();env.run.resources['rerolls']=1
    env.pending.append(('symbols',dict(forced_rarity=['rare']*3,or_better=True)));env._next_offer()
    env.step('reroll');assert 'or_better' not in env.offer['constraint']
    checks.append('forced queue crossing and original reroll constraint behavior')
    from pure_logic import PureRun,Symbol
    from pure_items import Item,acquire_item
    run=PureRun();run.inventory=[Symbol('coin')]*21;run.items=[Item('triple_coins_essence')]
    run.spin(indices=range(20));assert all(s.permanent_bonus==2 for s in run.inventory)
    assert len(run.persistent['bonuses'])==1
    run.add_symbol('coin');assert run.inventory[-1].permanent_bonus==2
    run.spin(indices=range(20));assert all(s.permanent_bonus==2 for s in run.inventory)
    run.phase='spin';run.inventory=[run.new_symbol('oyster')];run.resources['removals']=1
    run.persistent['bonuses'].append(dict(groups='gem',multiplier=2))
    run.remove_symbol(0);assert run.inventory[0].permanent_multiplier==2
    obs=env.reset();obs['persistent']['bonuses'].append(dict(type='coin',bonus=99));assert not env.run.persistent['bonuses']
    checks.append('permanent bonuses across spins, offscreen inventory, new drafts and removal spawns')
    env.reset();env._queue_symbol(force_pick=True);env._next_offer();assert 'skip' not in env.observe()['actions']
    env.run.resources['rerolls']=1;env.step('reroll');assert 'skip' not in env.observe()['actions']
    checks.append('hex forced choice survives rerolls')
    run=PureRun();run.inventory=[Symbol('coin')]*30+[Symbol('cat')];run.items=[Item('coin_on_a_string')]
    result=run.spin();assert [s.type for s in run.inventory]==['cat'] and len(run.history['removed'])==30
    assert result.income==92 and run.coins==92
    run=PureRun();run.inventory=[Symbol('clubs')]*4+[Symbol('cat')];run.items=[Item('flush')]
    run.spin();assert [s.type for s in run.inventory]==['cat'] and len(run.history['removed'])==4
    checks.append('pre-spin removers process offscreen inventory before layout and preserve income')
    for seed in range(20):
        obs=env.reset(seed)
        for _ in range(1000):
            if obs['terminal']:break
            choices=[a for a in obs['actions'] if not a.startswith('remove:')]
            picks=[a for a in choices if a.startswith('pick:')]
            obs,*_=env.step(env.run.rng.choice(picks) if picks else choices[0])
        else:raise AssertionError('Trajectory did not terminate')
    checks.append('20 supported-action trajectories terminate without engine')
    from pure_items import Item,DATA
    for action,t in [('remove:0','gray_pepper'),('reroll','lime_pepper'),('skip','pink_pepper')]:
        env.reset(5);env.run.items=[Item(t),Item(t+'_essence')]
        env.run.resources.update(rerolls=1,removals=1)
        if action!='remove:0':env.run.phase='choose_symbol';env.offer=dict(kind='symbols',cards=['coin','flower','cat'],constraint={})
        before=env.run.coins
        env.step(action)
        assert env.run.coins-before==DATA[t]['values'][0]+DATA[t+'_essence']['values'][0]
        assert all(i.type!=t+'_essence' for i in env.run.items)
        assert t+'_essence' in env.run.persistent['destroyed_types']
    checks.append('passive removal, reroll and skip rewards through public actions')
    threshold=DATA['guillotine_essence']['values'][0]
    for disabled in (False,True):
        for offset in (-2,-1):
            env.reset();env.run.inventory=[Symbol('coin',permanent_bonus=1)]
            env.run.items=[Item('guillotine_essence',disabled=disabled)]
            env.run.coins=threshold+offset
            obs,reward,terminal,*_=env.step('spin')
            assert terminal==(not disabled and offset==-1)
            if terminal:assert obs['phase']=='executed' and not obs['actions'] and reward==0
    env.reset();env.run.coins=threshold;env.run.phase='choose_item'
    env.offer=dict(kind='items',cards=['guillotine_essence'],constraint={})
    obs,*_=env.step('pick:0');assert obs['phase']=='executed'
    checks.append('guillotine essence threshold, disabled state and acquisition termination')
    report=dict(passed=len(checks),checks=checks,symbol_handlers=len(BASE),item_handlers=len(SUPPORTED),
                limitations=['decision tests are not live original-game differential tests',
                             'finite interaction coverage; no real-game winrate claim'])
    Path(__file__).with_name('pure-env-validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report))


if __name__=='__main__':main()

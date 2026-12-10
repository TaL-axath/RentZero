"""Item-control rules, lifecycle, decision boundaries and observable encoding."""
from copy import deepcopy
from dataclasses import replace
import json,math,random
from pure_env import PureDecisionEnv
from pure_items import Item,DATA,SUPPORTED,CATALOG
from pure_logic import Symbol,settle
from pure_encoding import StateEncoder
from pure_draft import EXCLUDED_ITEMS,draw_offer
from pure_controls import MANUAL

def fresh(*items):
    e=PureDecisionEnv();e.reset(1729,floor=20,unlocked=True)
    e.run.items=[Item.parse(i) for i in items];e.run.coins=10000
    return e

def finish_offers(e):
    while e.offer:e.step('pick:0' if e.offer['constraint'].get('force_pick') else 'skip')

def main():
    checks=[];encoder=StateEncoder()
    assert SUPPORTED==set(DATA)
    from pure_item_scope import EXTRA_OPERATION_ITEMS
    assert not EXCLUDED_ITEMS
    for t in DATA:
        e=fresh();e.run.phase='choose_item';e.offer=dict(kind='items',cards=[t],constraint={})
        if t in EXCLUDED_ITEMS:
            assert 'pick:0' not in e.observe()['actions']
            continue
        assert 'pick:0' in e.observe()['actions'];e.step('pick:0')
        assert any(i.type==t and not i.disabled for i in e.run.items)
    checks.append('All catalog items retain rule support; all board-operation items can be picked')
    e=fresh('pool_ball','popsicle','popsicle_essence','frozen_pizza_essence')
    assert [a for a in e.observe()['actions'] if a.startswith('toggle:')]==['toggle:0']
    old=e.run.items[0];e.step('toggle:0');assert e.run.items[0].disabled;e.step('toggle:0');assert e.run.items[0]==old
    e.run.boss.fine_print=[dict(num=31,dynamic_icon=None)]
    assert not any(a.startswith('toggle:') for a in e.observe()['actions'])
    checks.append('Toggle preserves state; immutable items and landlord clause 31 enforced')
    board=['coin']*20
    assert settle(board,items=['pool_ball']).income-settle(board,items=[Item('pool_ball',disabled=True)]).income==1
    e=fresh('rain_cloud');e.run.phase='choose_symbol';e.offer=dict(kind='symbols',cards=['rain'],constraint={})
    before=e.offer['cards'][:];e.step('toggle:0');assert e.offer['cards']==before
    assert encoder.ids['rarity:uncommon'] in next(t for t in encoder.encode(e.observe())['tokens'] if t['kind']==encoder.kinds['candidate'])['attributes']
    checks.append('Disabled passive effects and rarity changes; toggling never redraws visible cards')
    for t in MANUAL:
        e=fresh(Item(t,saved_value=30));e.passed={'cat','flower','pearl'}
        assert 'use:0' in e.observe()['actions'],t
        before=e.run.rng.getstate();e.step('use:0')
        assert t in e.run.persistent['destroyed_types'],t
        assert not any(i.type==t for i in e.run.items),t
        count=0
        while e.offer:
            encoder.encode(e.observe());e.step('skip');count+=1
        expected=DATA[t]['values'][0] if t.startswith('symbol_bomb') or t in ('lunchbox','adoption_papers') else sum(DATA[t]['values']) if t=='booster_pack' else 0
        assert count==expected,(t,count,expected)
    checks.append('Every manual consumable executes and all queued draft counts complete')
    for t,spawn in [('barrel_o_dwarves','dwarf'),('goldilocks','bear')]:
        e=fresh(t);n=sum(s.type==spawn for s in e.run.inventory);e.step('use:0')
        assert sum(s.type==spawn for s in e.run.inventory)-n==DATA[t]['values'][0]
    for t in ('blue_suits','red_suits','treasure_map'):
        e=fresh(t);assert 'use:0' not in e.observe()['actions']
        e.run.items=[Item(t,saved_value=DATA[t]['values'][0]-1)];e.step('spin');finish_offers(e)
        assert 'use:0' in e.observe()['actions'];e.step('use:0')
    checks.append('Direct additions and timed suit/chest unlocks')
    for t,coins in [('piggy_bank',25),('swear_jar',30)]:
        e=fresh(Item(t,saved_value=10));e.run.coins=0;e.run.spins_left=0;e.run.phase='rent_due'
        e.step('use:0');assert e.run.coins==coins and 'pay_rent' in e.observe()['actions']
        e.step('pay_rent');assert e.run.rent_paid==1
    e=fresh('coffee');e.run.phase='rent_due';e.run.spins_left=0;e.step('use:0');assert e.run.spins_left==1 and e.offer
    e=fresh('devils_deal');e.run.coins=3;e.run.phase='rent_due';e.run.spins_left=0
    n=len(e.run.inventory);e.step('use:0');assert e.run.rent_paid==1 and e.run.coins==3 and len(e.run.inventory)==n+6
    e=fresh(Item('piggy_bank',saved_value=20));e.run.coins=1;e.run.spins_left=1;e.step('spin')
    assert e.run.phase=='rent_due' and 'use:0' in e.observe()['actions']
    checks.append('Rent rescue occurs before terminal; banks, coffee and waived rent preserve timing')
    for t,n,rarity in [('comfy_pillow',1,'rare'),('comfy_pillow_essence',2,'very_rare')]:
        e=fresh(t);e.run.spins_left=n;spins=e.run.spins;e.step('use:0')
        assert e.run.spins==spins and e.run.phase=='rent_due';e.step('pay_rent')
        while e.offer['kind']!='items':e.step('skip')
        assert any(DATA[c]['rarity']==rarity for c in e.offer['cards'])
    checks.append('Pillows skip turns without settlement and grant the next item guarantee')
    e=fresh(Item('credit_card',saved_value=6));e.step('spin');assert len(e.offer['cards'])==20
    e.run.resources['rerolls']=1;e.step('reroll');assert len(e.offer['cards'])==20
    encoded=encoder.encode(e.observe());assert len([t for t in encoded['tokens'] if t['kind']==encoder.kinds['candidate']])==20
    e=fresh('credit_card_essence');e.step('spin');assert len(e.offer['cards'])==30
    assert 'credit_card_essence' in e.run.persistent['destroyed_types']
    e=fresh(Item('credit_card_essence',disabled=True));e.step('spin');assert len(e.offer['cards'])==3
    e.step('toggle:0');e.run.resources['rerolls']=1;e.step('reroll');assert len(e.offer['cards'])==30
    assert any(i.type=='credit_card_essence' for i in e.run.items)
    checks.append('Credit Card 20/30-slot offers, rerolls, disabled essence and visible-only encoding')
    board=['empty']*20;board[6]='cat';board[7]='diamond'
    assert settle(board,items=['copycat']).payouts[6]==5
    assert settle(board,items=[Item('copycat',disabled=True)]).payouts[6]==1
    board=['empty']*20
    for p in (0,1,2,5,6):board[p]='cat'
    board[7]='diamond';out=settle(board,items=['copycat_essence'])
    assert 'copycat_essence' in out.persistent['destroyed_types']
    assert all(out.board[p].permanent_multiplier==1.5 for p in (0,1,2,5,6))
    board=['empty']*20;board[0]='cat';board[1]='diamond'
    assert settle(board,persistent=out.persistent).payouts[0]==5
    checks.append('Copycat and connected-cat essence activation, persistent copying and multiplier')
    e=fresh('swapping_device');e.run.inventory=[Symbol('coin',permanent_bonus=i) for i in range(25)]
    before=e.run.spins;e.step('spin');assert e.run.phase=='board_modify' and e.run.spins==before
    obs=e.observe();assert len(obs['decision_context']['board'])==20
    enc=encoder.encode(obs);a=enc['actions'][enc['action_labels'].index('swap:0:19')]
    assert a['target']!=a['distribution'] and a['distribution']>=0
    mapping=e.run.pending_spin['mapping'];e.step('swap:0:19');assert e.run.spins==before+1
    assert not e.observe()['decision_context']['board']
    checks.append('Swaps see only the current board; two distinct targets; exactly one settlement')
    for t in ('oil_can','oil_can_essence','swapping_device_essence'):
        e=fresh(Item(t,saved_value=4 if t=='oil_can' else 0));e.step('spin')
        assert e.run.phase=='board_modify';e.step('respin:2' if t.startswith('oil') else 'swap:0:1')
        assert e.run.spins==1
    e=fresh(Item('oil_can',saved_value=4),'oil_can_essence','swapping_device','swapping_device_essence')
    e.step('spin')
    for a in ('respin:0','respin:4','swap:0:1','swap:2:3'):e.step(a)
    assert e.run.spins==1
    assert next(i.saved_value for i in e.run.items if i.type=='oil_can_essence')==2
    assert next(i.saved_value for i in e.run.items if i.type=='swapping_device_essence')==2
    checks.append('Oil/swap ordering, essence counters include ordinary uses, one spin charge')
    for t in ('oil_can_essence','swapping_device_essence'):
        e=fresh(Item(t,saved_value=6));e.step('spin');e.step('respin:0' if t.startswith('oil') else 'swap:0:1')
        assert t in e.run.persistent['destroyed_types'] and not any(i.type==t for i in e.run.items)
        e=fresh(Item(t,saved_value=6,destroy_counters=2));e.step('spin');e.step('respin:0' if t.startswith('oil') else 'swap:0:1')
        item=next(i for i in e.run.items if i.type==t);assert item.destroy_counters==1 and item.saved_value==0
    checks.append('Seventh device use consumes essence, Popsicle charges reset counters')
    for size in (5,20,25,40,80):
        for seed in range(10):
            e=fresh('oil_can_essence','swapping_device');e.run.rng.seed(seed)
            e.run.inventory=[Symbol('coin',permanent_bonus=i) for i in range(size)]
            e.step('spin');hidden=deepcopy(e.run.pending_spin['reels'])
            visible=deepcopy(e.observe());state=encoder.encode(visible)
            e.run.rng.seed(seed+1000);assert encoder.encode(e.observe())==state
            assert 'reels' not in visible['decision_context']
            e.step('respin:2');reels=e.run.pending_spin['reels']
            ids=[x for reel in reels for _,x in reel if x is not None]
            assert sorted(ids)==list(range(size))
            for col in (0,1,3,4):
                assert [x for row,x in hidden[col] if row==-1]==[x for row,x in reels[col] if row==-1]
            e.step('swap:0:19');assert e.run.spins==1
    checks.append('50 reel layouts conserve every instance, retain other top slots, hide RNG/offscreen layout')
    # Temporary boosts must change only this settlement, not permanent growth.
    e=fresh('swapping_device_essence');e.run.inventory=[Symbol('coin') for _ in range(20)]
    e.step('spin');assert e.run.coins==9999;e.step('swap:0:1')
    assert e.run.coins==10021 and all(s.permanent_multiplier==1 for s in e.run.inventory)
    checks.append('Spin cost charged before board decision; swap boost is temporary and applied exactly once')
    print(json.dumps(dict(passed=len(checks),checks=checks),indent=2))

if __name__=='__main__':main()

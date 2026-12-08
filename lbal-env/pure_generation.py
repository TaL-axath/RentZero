"""Multi-form spin ledger. Newborn symbols participate in the same spin.

All supported symbols use this ledger. Unknown content is rejected rather than
falling back to base payouts; recorded original-game fixtures verify callbacks.
"""
from dataclasses import dataclass, field, replace
from collections import Counter
import random
import math
from pure_items import ItemRules, CATALOG, GROUPS
from pure_symbol_rules import CONSUMERS, BUFF_GROUPS

GEN_NAMES={'banana','banana_peel','coconut','urn','big_urn','hooligan',
           'king_midas','bar_of_soap',*(f'matryoshka_doll_{i}' for i in range(1,6))}
GEN_BASE={t:int(CATALOG['symbols'][t]['value']) for t in GEN_NAMES}
RANDOM_SPAWN={'chicken':('egg','golden_egg'),'goose':('golden_egg',),
              'cow':('milk',),'oyster':('pearl',),'beehive':('honey',),'tomb':('spirit',)}
RANDOM_NAMES=set(RANDOM_SPAWN)|{'egg','chick'}
CYCLIC={'snail','magpie','owl','sloth','turtle','crow','robin_hood'}
ADDITIONAL=CYCLIC|{'apple','martini','highlander','ruby','emerald','strawberry','billionaire','moon','omelette','sand_dollar','jellyfish','pufferfish'}
SUITS={'clubs','spades','hearts','diamonds'}
CARDS=SUITS|{'joker','card_shark','wildcard'}
CHESTS={'lockbox','safe','treasure_chest','mega_chest'}
GEMS_KEYS=CHESTS|{'amethyst','pear','dame','key','magic_key','thief','bounty_hunter'}
VOIDS={'void_creature','void_fruit','void_stone'}
DICE={'d3','d5'}
SPECIAL=VOIDS|DICE|{'gambler'}
STATEFUL={'diver','light_bulb'}
GROUP_GENERATORS={'seed','peach','pinata','ore','big_ore','bartender','miner','golem'}
ITEM_GENERATORS={'mine','chemical_seven','hustler','item_capsule'}
PROTECTION={'dove'}
HISTORICAL={'frozen_fossil','eldritch_beast','time_capsule'}
HEXES={t for t in CATALOG['symbols'] if t.startswith('hex_of_')}
BOMBS={'midas_bomb'}
# Symbols registering a destroyed=true follow-up, including the beer/wine
# statistics callbacks: evaluating these predicates also registers dove growth.
DESTROY_FOLLOWUP=CHESTS|VOIDS|{'ore','big_ore','thief','pinata','lucky_capsule','moon',
    'tomb','urn','big_urn','hustler','buffing_powder','rarity_capsule','item_capsule',
    'banana','golem','coconut','reroll_capsule','removal_capsule','tedium_capsule',
    'target','billionaire','frozen_fossil','present','essence_capsule','comedian',
    'time_capsule','peach','wine','beer','gambler',*(f'matryoshka_doll_{i}' for i in range(1,5))}


@dataclass
class Form:
    uid:int
    pos:int
    symbol:object
    dead:bool=False
    bonuses:dict=field(default_factory=dict)
    multipliers:dict=field(default_factory=dict)
    fired:set=field(default_factory=set)
    wildcard:bool=False
    removed:bool=False
    counted:dict=field(default_factory=dict)
    death_wave:int=-1
    blocked_sources:set=field(default_factory=set)


def settle_generated(board, *, items=(), trace=True, rng=None, directions=None, spawn_positions=None, probability_rolls=None,dice_rolls=None,group_roll=None,group_choice=None,rent_paid=0,history=None,hex_targets=None,spins_left=2,persistent=None,pre_credits=None,context=None):
    from pure_logic import Symbol, Settlement, Event, BASE, ARROWS, CAPSULES, ORDER, NEIGHBORS, ray_targets, UnsupportedRule
    base={**BASE,**GEN_BASE,**{t:int(CATALOG['symbols'][t]['value']) for t in RANDOM_NAMES|ADDITIONAL|CARDS|GEMS_KEYS|SPECIAL|STATEFUL|GROUP_GENERATORS|ITEM_GENERATORS|PROTECTION|HISTORICAL|HEXES|BOMBS}};rng=rng or random.Random();rules=ItemRules(items,UnsupportedRule,persistent,context)
    from pure_persistent import apply_bonuses
    history={k:list((history or {}).get(k,())) for k in ('destroyed','removed')}
    rules.context['history']=history
    rules.context['spins_left']=spins_left
    fp=rules.fine_print
    wolf_conversion='quigley_the_wolf_essence' in rules.persistent['destroyed_types']
    fossil_diff=sum('fossillikes' in GROUPS[t] for entries in history.values() for t in entries)
    if len(board)!=20:raise ValueError('Expected 20 cells')
    current=[];forms=[];events=[];queued=[];overflow=[];dead_forms=[]
    forced=[];resources=dict(rerolls=0,removals=0,essences=0);arrow_dirs={};placements=iter(spawn_positions or [])
    generated_count=0
    clumps_dirty=True
    specified=spawn_positions is not None
    item_dice_rolls={t:(rng.randint(1,3 if t=='d3' else 5) if dice_rolls is None else dice_rolls.get('reroll:'+t,1)) for t in DICE} if rules.count('reroll') and not rules.count('reroll_essence') else {}
    seed_trials={};seed_natural={};rolls={};hex_victims={};drained=set();draft_effect=None
    def succeeds(f,n):
        if fp.has(13,f.symbol.type):return False
        key=(f.uid,n)
        if key not in rolls:
            rolls[key]=rng.random()*100 if probability_rolls is None else probability_rolls.get(f'{f.pos}:{f.symbol.type}:{n}',99.999)
        t=f.symbol.type;factor=2 if n==0 and fp.has(8,t) else 1
        if f'spawner{n}' in GROUPS[t]:factor*=2**rules.count('conveyor_belt')
        if 'spawner0' in GROUPS[t]:factor*=2**rules.persistent['destroyed_items'].count('conveyor_belt_essence')
        if t=='chicken' or t=='egg' and n==0:factor*=3**rules.count('chicken_coop')
        chance=CATALOG['symbols'][t]['values'][n]
        if t=='rabbit':chance=15*rules.count('shedding_season')
        if t=='seed':
            if f.uid in seed_trials:return seed_trials[f.uid]
            growers=[g for g in forms if g.symbol.type in ('rain','sun','farmer') and adjacent(g,f)]
            registered=f.uid>=20 or any(ORDER.index(g.pos)<ORDER.index(f.pos) for g in growers)
            chance+=50*rules.count('fertilizer')+sum(CATALOG['symbols'][g.symbol.type]['values'][1] for g in growers if registered)
            seed_trials[f.uid]=chance*factor>=rolls[key]
            return seed_trials[f.uid]
        return chance*factor>=rolls[key]
    def item_succeeds(f,t,n):
        key=(f.uid,t,n)
        if key not in rolls:rolls[key]=rng.random()*100 if probability_rolls is None else probability_rolls.get(f'{f.pos}:{t}:{n}',99.999)
        return CATALOG['items'][t]['values'][n]*rules.count(t)>=rolls[key]
    group_draws={};capsule_history={};queue_epochs={}
    def group_child(f,group,key,minimum=None):
        from pure_random_groups import choose_group
        from pure_draft import symbol_rarity_overrides
        if (f.uid,key) not in group_draws:
            luck=3**rules.count('lucky_carrot')*5**rules.count('golden_carrot')
            for g in forms:
                if g.symbol.type=='shiny_pebble':luck*=1.1
                if g.symbol.type=='rabbit_fluff':luck*=1.2
                if g.symbol.type=='cat' and rules.count('lucky_cat'):luck*=1.3*rules.count('lucky_cat')
                if g.symbol.type=='hex_of_tedium' and not rules.hex_suppressed():luck*=.7
            group_draws[f.uid,key]=choose_group(group,rng,minimum=minimum,rent_paid=rent_paid,multiplier=luck,roll=group_roll,choice=group_choice,rarity_overrides=symbol_rarity_overrides(rules.items,rules.persistent))
        return group_draws[f.uid,key]
    item_choices=iter((context or {}).get('item_choices',[]))
    def capsule_item():
        from pure_items import DATA
        pool=sorted(t for t,row in DATA.items() if row['rarity']=='common' and t not in {i.type for i in rules.items})
        exhausted=not pool
        if exhausted:pool=sorted(t for t,row in DATA.items() if row['rarity']=='common')
        chosen=next(item_choices,None)
        if chosen is not None and chosen not in pool:raise ValueError('Forced item is outside the capsule pool: '+chosen)
        return (chosen if chosen is not None else rng.choice(pool)),exhausted
    initial=tuple(Symbol.parse(s) for s in board)
    def emit(phase,kind,source,target,amount):
        if trace:events.append(Event(phase,kind,source,target,amount))
    def birth(pos,s,initial=False):
        s=Symbol.parse(s)
        if not initial:s=apply_bonuses(s,rules.persistent['bonuses'])
        if s.type not in base:raise UnsupportedRule(f'Generation reaches unsupported symbol {s.type}')
        count=s.times_displayed+1 if initial else int(CATALOG['symbols'][s.type]['rarity'] is not None)
        f=Form(len(forms),pos,replace(s,times_displayed=count));forms.append(f)
        f.wildcard=s.type=='wildcard' or (s.type=='cat' and not fp.no_effect('cat') and (rules.count('copycat') or 'copycat_essence' in rules.persistent['destroyed_types']))
        bonuses=[0];multis=[1];rules.modify([f.symbol],bonuses,multis)
        f.bonuses['item']=bonuses[0];f.multipliers['item']=multis[0]
        for source,positions,multiplier in (context or {}).get('board_multipliers',[]):
            if pos in positions:f.multipliers[source]=multiplier
        f.bonuses['fine_print'],f.multipliers['fine_print']=fp.modifiers(s.type,CATALOG['symbols'][s.type]['rarity'])
        if base[s.type]+s.permanent_bonus+bonuses[0]<0:
            f.bonuses['tax']=rules.count('tax_evasion')
            if base[s.type]+s.permanent_bonus+bonuses[0]+f.bonuses['tax']<0 and rules.count('tax_evasion_essence'):
                f.bonuses['tax_essence']=25*rules.count('tax_evasion_essence');rules.consumed.add('tax_evasion_essence')
        if s.type in ('rabbit','rabbit_fluff') and pos%5==0:f.multipliers['lefty']=2**rules.count('lefty_the_rabbit')*3**rules.count('lefty_the_rabbit_essence')
        if not initial:
            counted=Counter(g.symbol.type for g in forms if g.symbol.type!='empty')
            for g in forms:
                if g.pos==pos or g.pos in rules.adjacent(pos,NEIGHBORS):g.counted=counted
        return f
    for i,s in enumerate(initial):current.append(birth(i,s,True))
    for f in forms:f.counted=Counter(s.type for s in initial if s.type!='empty')
    def value(f,override=None):
        if f.pos in drained:return 0
        n=(base[f.symbol.type] if override is None else override)+f.symbol.permanent_bonus+sum(f.bonuses.values())
        if n<0 and 'tax' not in f.bonuses:
            f.bonuses['tax']=rules.count('tax_evasion');n+=f.bonuses['tax']
        if n<0 and fp.has(16) and 'fine_print_negative' not in f.bonuses:
            f.bonuses['fine_print_negative']=-1;n-=1
        if n<0:return n
        m=f.symbol.permanent_multiplier
        for x in f.multipliers.values():m*=x
        return math.floor(n*m+0.5)
    def group(f,g):return g in GROUPS[f.symbol.type]
    def clear_sky():return rules.count('clear_sky') or 'clear_sky_essence' in rules.consumed or 'clear_sky_essence' in rules.persistent['destroyed_types']
    def adjacent(a,b):return b.pos in rules.adjacent(a.pos,NEIGHBORS) or a.symbol.type in ('sun','moon') and clear_sky() and a.pos!=b.pos
    def protected(f):return any(g.symbol.type=='dove' and adjacent(g,f) for g in forms)
    def bonus(dst,key,n):
        if key not in dst.bonuses and dst.symbol.type in ('amethyst','pear') and isinstance(key,tuple):
            dst.symbol=replace(dst.symbol,permanent_bonus=dst.symbol.permanent_bonus+1)
        dst.bonuses[key]=n
    def multiply(dst,key,n):
        if key not in dst.multipliers and dst.symbol.type in ('amethyst','pear') and isinstance(key,tuple):
            amount=(2 if rules.count('capsule_machine') else 1)*(3 if rules.count('capsule_machine_essence') else 1) if key[0]=='capsule' else 1
            dst.symbol=replace(dst.symbol,permanent_bonus=dst.symbol.permanent_bonus+amount)
        dst.multipliers[key]=n
    def generate(src,types,key):
        if key in src.fired:return
        src.fired.add(key)
        queue_epochs[src.uid,key]=wave
        for t in types:queued.append((src.pos,t,src.uid,key));emit('generate','enqueue',src.pos,-1,t)
    consumers={**CONSUMERS,'cat':('milk','fixed_type'),'mouse':('cheese','fixed_type'),'hooligan':('spiritbox','fixed'),'robin_hood':('robinhates','fixed'),'dame':('martini','fixed_type'),'bounty_hunter':('thief','fixed_type'),'diver':('poslikes','permanent'),'miner':('minerlikes','fixed')}
    consumer_values={'cat':9,'mouse':20,'dame':40,'bounty_hunter':20}
    if rules.count('zaroffs_contract'):
        consumers['bounty_hunter']=('human','fixed');consumer_values['bounty_hunter']=CATALOG['items']['zaroffs_contract']['values'][0]*rules.count('zaroffs_contract')
    reward_done=set();dynamic=[];pending_rewards=[];alias_replayed=set();snapshots=[tuple(f.symbol for f in current)]
    def rebind_old_callback(pos):
        # Item acquisition and an adjacent arrow's completion refresh incoming
        # callbacks. Refilling a destroyed void source rebinds that retained
        # callback to the new source-form ID as well as its original form.
        item_refresh=any('item_grant' in source.fired and source.symbol.type!='mine' for source in forms)
        for old in forms:
            if old.pos!=pos or not old.dead or old.symbol.type not in VOIDS:continue
            for dst in current:
                arrow_refresh=any(a.uid in arrow_dirs and adjacent(a,dst) and dst.pos in ray_targets(a.pos,arrow_dirs[a.uid]) for a in forms)
                if dst.symbol.type=='empty' and adjacent(old,dst) and (item_refresh or arrow_refresh):
                    bonus(dst,('void_rebind',old.uid,current[pos].uid),CATALOG['symbols'][old.symbol.type]['values'][0])
        # add_conditional_effects re-adds a target's given_effects after restoring
        # its current form. The shared callback gets a new t_pdi. If a previously
        # consumed cell is refilled AFTER its consumer, this is a new effect ID,
        # even though the original destroyed food still supplies the predicate.
        for f in forms:
            if not f.dead or f.symbol.type not in consumers:continue
            dst=current[f.pos];wanted,mode=consumers[f.symbol.type]
            if dst.symbol.type=='empty' or dst is f or (f.uid,dst.uid) in alias_replayed or f.pos==pos:continue
            if mode not in ('fixed','fixed_type'):continue
            if pos not in rules.adjacent(f.pos,NEIGHBORS):continue
            # given_effect_hashes keeps only the first equal callback, including
            # one registered on a neighbor that is not a valid food target.
            alias_replayed.add((f.uid,dst.uid))
            if f.symbol.type==wanted if mode=='fixed_type' else group(f,wanted):
                vals=CATALOG['symbols'][f.symbol.type]['values']
                amount=consumer_values.get(f.symbol.type,vals[3] if f.symbol.type=='robin_hood' else vals[0])
                bonus(f,('rebind_self',dst.uid),amount)
            food=next((g for g in forms if g.pos==pos and g.dead and (f.uid,g.uid) in reward_done),None)
            if food is None:continue
            vals=CATALOG['symbols'][f.symbol.type]['values']
            amount=consumer_values.get(f.symbol.type,vals[3] if f.symbol.type=='robin_hood' else vals[0])
            bonus(dst,('rebind',f.uid,food.uid),amount)
            # A retained callback is also registered on its target cell itself.
            # A destroyed consumer can satisfy its own food predicate there.
            if f.symbol.type==wanted if mode=='fixed_type' else group(f,wanted):
                bonus(f,('rebind_self',dst.uid),amount)
    def trigger_permanent(t):
        additions=rules.trigger_permanent(t)
        for form in forms:form.symbol=apply_bonuses(form.symbol,additions)

    def grant_reward(f,g,mode,amount):
        if f.symbol.type=='bounty_hunter' and g.symbol.type=='thief':
            trigger_permanent('wanted_poster_essence')
            if rules.count('zaroffs_contract'):amount+=20
        if f.symbol.type=='bear':trigger_permanent('maxwell_the_bear_essence')
        if f.symbol.type=='toddler' and g.symbol.type=='candy':trigger_permanent('jackolantern_essence')
        if mode=='permanent':f.symbol=replace(f.symbol,permanent_bonus=f.symbol.permanent_bonus+amount)
        elif mode=='value':dynamic.append((current[f.pos] if f.dead else f,g,amount,(f.uid,g.uid)))
        else:bonus(current[f.pos] if f.dead else f,('consume',f.uid,g.uid),amount)
    def flush_rewards(pos=None):
        for entry in tuple(pending_rewards):
            if pos is None or entry[1].pos==pos:
                grant_reward(*entry);pending_rewards.remove(entry)
    cm=2**rules.count('capsule_machine')*3**rules.count('capsule_machine_essence')
    for wave in range(1000):
        changed=False;marks=set();blast_marks=set();links=[];transforms=[];bomb_wave=False;pan_sources=[]
        if any(f.symbol.type=='sun' and g.symbol.type=='moon' and adjacent(f,g) for f in forms for g in forms):trigger_permanent('clear_sky_essence')
        additions=rules.activate_permanent([f.symbol for f in current])
        if 'copycat_essence' in rules.consumed:
            for f in forms:
                if f.symbol.type=='cat' and not fp.no_effect('cat'):f.wildcard=True
        if additions:
            for f in forms:f.symbol=apply_bonuses(f.symbol,additions)
        if clumps_dirty and (rules.count('rusty_gear') or rules.count('rusty_gear_essence')):
            clumps_dirty=False
            from pure_clumps import components
            qualified={n for part in components([f.symbol for f in current],lambda n:rules.adjacent(n,NEIGHBORS)) if len(part)>=3 for n in part}
            for f in forms:
                if not f.dead:f.multipliers.pop('rusty_gear',None)
                if rules.count('rusty_gear') and f.pos in qualified and f.symbol.type==current[f.pos].symbol.type:f.multipliers['rusty_gear']=2**rules.count('rusty_gear')
            if qualified and rules.count('rusty_gear_essence') and 'rusty_gear_essence' not in rules.consumed:
                rules.consumed.add('rusty_gear_essence')
                for n in qualified:current[n].symbol=replace(current[n].symbol,permanent_multiplier=current[n].symbol.permanent_multiplier*1.5)
        # All previous forms retain their registered effects. Keys are form IDs,
        # so a new food in the same cell is a genuinely new target.
        counts=Counter(f.symbol.type for f in forms if f.symbol.type!='empty')
        for f in sorted(forms,key=lambda f:(f.pos%5,f.pos//5,f.uid)):
            t=f.symbol.type;v=CATALOG['symbols'][t]['values'];s=f.symbol
            if fp.no_effect(t):continue
            if f.symbol.type=='item_capsule' and 'item_grant' not in f.fired and not protected(f):
                f.fired.add('item_grant')
                for draw in range(cm):
                    item,exhausted=capsule_item()
                    emit('item','acquire',f.pos,-1,item)
                    if exhausted:
                        # Once the unowned pool is exhausted the original
                        # special array picks ONE owned item for all remaining
                        # copies. Direct count increments do not fire acquire
                        # callbacks; a disabled existing item gets one add_item.
                        remaining=cm-draw
                        existing=next(i for i in rules.items if i.type==item)
                        if existing.disabled:rules.add_item(item);remaining-=1
                        rules.items=[replace(i,count=i.count+remaining) if i.type==item else i for i in rules.items]
                        rules.active={i.type:i for i in rules.items if not i.disabled}
                        break
                    rules.add_item(item)
                for g in forms:
                    bonuses=[0];multis=[1];rules.modify([g.symbol],bonuses,multis)
                    g.bonuses['item']=bonuses[0];g.multipliers['item']=multis[0]
                if rules.count('reroll') and not item_dice_rolls:
                    item_dice_rolls={t:(rng.randint(1,3 if t=='d3' else 5) if dice_rolls is None else dice_rolls.get('reroll:'+t,1)) for t in DICE}
                if rules.count('capsule_machine_essence'):rules.consumed.add('capsule_machine_essence')
            if t=='dog' and (rules.count('quigley_the_wolf') or wolf_conversion) and current[f.pos] is f:transforms.append((f,'wolf'))
            for item,g,index in (('lockpick','chest',0),('lockpick_essence','chest',1),('grave_robber','spiritbox',0)):
                if rules.count(item) and group(f,g) and not f.dead and item_succeeds(f,item,index):marks.add(f.uid)
            if group(f,'omelettestuff') and (rules.count('frying_pan') or rules.count('frying_pan_essence')):
                for g in current:
                    if g.symbol.type=='egg' and adjacent(f,g):
                        marks.add(g.uid);pan_sources.append((f,g))
            if t=='billionaire' and rules.count('guillotine') and not f.dead:marks.add(f.uid)
            if t=='rabbit' and any(g.symbol.type=='turtle' and adjacent(f,g) for g in forms):trigger_permanent('turtle_and_rabbit_essence')
            if t=='midas_bomb':
                if not f.dead:marks.add(f.uid)
                elif 'explode' not in f.fired:
                    bomb_wave=True
                    f.fired.add('explode')
                    for g in forms:
                        same_batch=g.dead and g.death_wave==f.death_wave
                        if (current[g.pos] is g or same_batch) and g.symbol.type!='empty' and adjacent(f,g):
                            marks.add(g.uid)
                            blast_marks.add(g.uid)
                            if not protected(g):multiply(g,('bomb',f.uid),v[0])
            if t in HEXES and not rules.hex_suppressed():
                if t=='hex_of_thievery' and succeeds(f,0):bonus(f,'steal',-v[1])
                if t=='hex_of_midas' and succeeds(f,0):generate(f,['coin'],'hex_midas')
                if t in ('hex_of_emptiness','hex_of_hoarding') and spins_left!=1 and draft_effect is None and succeeds(f,0):
                    draft_effect='skip' if t=='hex_of_emptiness' else 'pick'
                if t in ('hex_of_draining','hex_of_destruction'):
                    if f.uid not in hex_victims:
                        pool=[g for g in current if g.symbol.type!='empty' and adjacent(f,g)]
                        if pool:
                            target=(hex_targets or {}).get(str(f.pos))
                            hex_victims[f.uid]=next((g for g in pool if g.pos==target),pool[0]) if hex_targets is not None else rng.choice(pool)
                    g=hex_victims.get(f.uid)
                    if g and succeeds(f,0):
                        if t=='hex_of_draining':drained.add(g.pos)
                        elif not f.dead and not g.dead and current[g.pos] is g:marks.add(g.uid)
            if t in DICE:
                if 'die' not in f.fired:
                    f.fired.add('die')
                    roll=v[1] if rules.count('lucky_dice') or rules.count('lucky_dice_essence') else (rng.randint(v[0],v[1]) if dice_rolls is None else dice_rolls.get(f'{f.pos}:{t}',v[0]))
                    if type(roll) is not int or not v[0]<=roll<=v[1]:raise ValueError('Invalid die roll')
                    bonus(f,'die',roll)
                if 'item_reroll' not in f.fired and (rules.count('reroll') or rules.count('reroll_essence')) and 1<=sum(f.bonuses.values())<(2 if t=='d3' else 3):
                    f.fired.add('item_reroll')
                    roll=v[1]*rules.count('reroll_essence') if rules.count('reroll_essence') else item_dice_rolls[t]
                    f.bonuses={'die':roll}
                    rules.increment('reroll_essence')
                if f.bonuses['die']==1:
                    marks.update(g.uid for g in current if g.symbol.type=='gambler')
            if t in VOIDS:
                for g in forms:
                    if g.symbol.type=='empty' and adjacent(f,g):bonus(g,('void',f.uid),v[0])
                if current[f.pos] is f and not any(g.symbol.type=='empty' and adjacent(f,g) for g in current):marks.add(f.uid)
            if t=='light_bulb':
                for g in forms:
                    if group(g,'gem') and adjacent(f,g):
                        if ('lit',g.uid) not in f.fired:
                            f.fired.add(('lit',g.uid));f.symbol=replace(f.symbol,saved_value=f.symbol.saved_value+1)
                        multiply(g,('symbol',f.uid),v[0])
                if f.symbol.saved_value>=v[1]:marks.add(f.uid)
            if t=='seed' and current[f.pos] is f and not fp.has(34):
                natural=succeeds(f,0);seed_natural[f.uid]=natural
                if not natural and not rules.count('watering_can'):continue
                child=group_child(f,'plant','grow','very_rare' if rules.count('fertilizer_essence') else 'rare' if rules.count('fertilizer') else 'uncommon' if rules.count('compost_heap') else None)
                if child:transforms.append((f,child))
            if t=='bartender' and succeeds(f,0):
                child=group_child(f,'booze','drink')
                if child:generate(f,[child],'drink')
            if t=='golem' and s.times_displayed>=v[0]-(1000000 if rules.count('time_machine_essence') else 2*rules.count('time_machine')):marks.add(f.uid)
            if t=='frozen_fossil' and s.times_displayed>=v[0]-(1000000 if rules.count('time_machine_essence') else 5*rules.count('time_machine'))-v[1]*fossil_diff:marks.add(f.uid)
            if t=='eldritch_beast':
                bonus(f,'fossil',fossil_diff*v[0])
                marks.update(g.uid for g in current if group(g,'fossillikes') and adjacent(f,g))
            if t=='time_capsule':marks.add(f.uid)
            if t=='mine':
                generate(f,['ore'],'mine')
                if s.times_coins_given>=v[0]-1:
                    marks.add(f.uid)
                    if 'item_grant' not in f.fired and not protected(f):
                        f.fired.add('item_grant');rules.add_item('mining_pick')
            if t in ('chemical_seven','hustler','item_capsule'):
                marks.add(f.uid)
                if t!='item_capsule' and 'item_grant' not in f.fired and not protected(f):
                    f.fired.add('item_grant');rules.add_item('lucky_seven' if t=='chemical_seven' else 'pool_ball',cm if t=='hustler' else 1)
            if t in ('rabbit','wine') and s.times_displayed==v[1] and 'grow' not in f.fired:
                f.fired.add('grow');f.symbol=replace(s,permanent_bonus=s.permanent_bonus+v[0])
            if t in CYCLIC and (s.times_displayed>=v[1]+int(fp.has(12,t))-(rules.count('checkered_flag') if t!='crow' else 0) or rules.count('checkered_flag_essence') and group(f,'slow')) and 'cycle' not in f.fired:
                f.fired.add('cycle');bonus(f,'cycle',v[0]);f.symbol=replace(f.symbol,times_displayed=0)
            if t in ('ruby','emerald','strawberry') and f.counted.get(t,0)>=v[1]:bonus(f,'pair',v[0])
            if t in SUITS:
                if sum(counts[k] for k in SUITS)>=v[2]:bonus(f,'suit_count',v[1])
                for g in forms:
                    if g.symbol.type in SUITS and adjacent(f,g):
                        same=(t in ('clubs','spades'))==(g.symbol.type in ('clubs','spades'))
                        if same or rules.count('fifth_ace'):bonus(g,('suit',f.uid),v[0]*(1 if same else rules.count('fifth_ace')))
            if t in ('joker','card_shark'):
                for g in forms:
                    if g.symbol.type in SUITS and adjacent(f,g):
                        if t=='joker':multiply(g,('joker',f.uid),v[0])
                        else:g.wildcard=True
            if t=='coal' and s.times_displayed>=20-(1000000 if rules.count('time_machine_essence') else 5*rules.count('time_machine')) and current[f.pos] is f:
                transforms.append((f,'diamond'))
            if t in ('diamond','watermelon','cultist','ninja'):
                n=f.counted.get(t,1)-1
                bonus(f,'count',(-1+2*rules.count('cursed_katana'))*n if t=='ninja' else n+int(t=='cultist' and f.counted.get(t,0)>=3))
            if t=='anchor' and f.pos in (0,4,15,19):bonus(f,'corner',4)
            if t=='crab':bonus(f,'row',3*sum(g is not f and g.pos//5==f.pos//5 and g.symbol.type=='crab' for g in forms))
            if t=='dog' and any(group(g,'doglikes') and adjacent(f,g) for g in forms):bonus(f,'dog',2)
            if t=='rabbit':
                if rules.count('shedding_season') and succeeds(f,0):generate(f,['rabbit_fluff'],'shedding')
                if rules.count('shedding_season_essence'):
                    generate(f,['rabbit_fluff']*5,'shedding_essence');rules.consumed.add('shedding_season_essence')
            if t=='rabbit':multiply(f,'carrot',3**rules.count('lucky_carrot')*5**rules.count('golden_carrot')*2.5**rules.persistent['destroyed_items'].count('lucky_cat_essence'))
            if t in ('ninja','mouse') and any(g.symbol.type==('mouse' if t=='ninja' else 'ninja') and adjacent(f,g) for g in forms):trigger_permanent('ninja_and_mouse_essence')
            if t in ('ninja','mouse') and rules.count('ninja_and_mouse') and any(g.symbol.type==('mouse' if t=='ninja' else 'ninja') and adjacent(f,g) for g in forms):multiply(f,'ninja_mouse',6**rules.count('ninja_and_mouse'))
            if t in ARROWS:
                if 'directions' not in f.fired:
                    f.fired.add('directions');n=2 if rules.count('quiver') or rules.count('quiver_essence') else 1
                    ds=list((directions or {}).get(f.pos,rng.sample(range(1,9),n)))
                    if len(ds)!=n or len(set(ds))!=n or any(d not in range(1,9) for d in ds):raise ValueError('Invalid arrow directions')
                    arrow_dirs[f.uid]=ds
                targets=ray_targets(f.pos,arrow_dirs[f.uid])
                if not targets and rules.count('quiver_essence'):rules.consumed.add('quiver_essence')
                for g in forms:
                    if g.pos in targets:multiply(g,('arrow',f.uid),ARROWS[t])
                for g in current:
                    if g.pos in targets and g.symbol.type=='target':marks.add(g.uid)
            if t in CAPSULES:
                if not f.dead:marks.add(f.uid)
                if 'capsule' not in f.fired:
                    f.fired.add('capsule')
                    key={'reroll_capsule':'rerolls','removal_capsule':'removals','essence_capsule':'essences'}.get(t)
                    if key and not protected(f):resources[key]+=cm
                    if t in ('rarity_capsule','tedium_capsule'):forced.append(dict(forced_rarity=['rare' if t=='rarity_capsule' else 'common']*cm,or_better=t=='rarity_capsule'))
                if t=='lucky_capsule' and not protected(f):bonus(f,'capsule',10*cm)
                if t=='tedium_capsule' and not protected(f):bonus(f,'capsule',5*cm)
                if t=='buffing_powder':
                    for g in forms:
                        if adjacent(f,g):multiply(g,('capsule',f.uid),2**cm)
            if t in BUFF_GROUPS or t in ('bee','rain','sun','king_midas','billionaire','moon','robin_hood','omelette','dame'):
                for g in forms:
                    near=adjacent(f,g) or (t in ('sun','moon') and rules.count('clear_sky') and f.pos!=g.pos)
                    if not near:continue
                    wanted=BUFF_GROUPS.get(t,{'bee':'beelikes','rain':'flower','sun':'flower','king_midas':'coin','billionaire':'richlikes','moon':'night','robin_hood':'robinlikes','omelette':'omelettestuff','dame':'gem'}.get(t))
                    matches=g.symbol.type==wanted if t in ('rain','sun','king_midas') else group(g,wanted)
                    if matches and f.uid not in g.blocked_sources:
                        if t=='rain':trigger_permanent('rain_cloud_essence')
                        if t=='robin_hood':bonus(g,('symbol',f.uid),v[2])
                        elif t=='omelette':bonus(f,'ingredient',v[0])
                        else:multiply(g,('symbol',f.uid),v[0])
                        if t=='bee':bonus(f,('bee',g.uid),1)
            if t=='comedian' and rules.count('dark_humor'):
                for g in forms:
                    if adjacent(f,g) and group(g,'darkhumor'):multiply(g,('dark_humor',f.uid),3**rules.count('dark_humor'))
            if t in consumers:
                wanted,mode=consumers[t];amount=consumer_values.get(t,v[0] if v else 0)
                if t=='robin_hood':amount=v[3]
                if t=='dame':amount=v[1]
                for g in tuple(forms):
                    rebound_self=f.dead and f.pos==g.pos and g.uid>f.uid
                    if not (adjacent(f,g) or rebound_self) or not ((g.symbol.type==wanted if mode=='fixed_type' else group(g,wanted)) or (t=='dwarf' and rules.count('dwarven_anvil') and group(g,'minerlikes'))):continue
                    if t=='bounty_hunter' and not protected(g) and rules.count('zaroffs_contract_essence'):rules.consumed.add('zaroffs_contract_essence')
                    if t in ('cat','monkey','dwarf') and not protected(g):
                        trigger_permanent({'cat':'pizza_the_cat_essence','monkey':'oswald_the_monkey_essence','dwarf':'dwarven_anvil_essence'}[t])
                    if not rebound_self and not g.dead and current[g.pos] is g:
                        if t=='diver':transforms.append((g,'empty'))
                        else:marks.add(g.uid)
                    if (f.uid,g.uid) not in reward_done:links.append((f,g,mode,amount))
            if t in ('bubble','spirit') and s.times_coins_given >= (2 if t=='bubble' else 3) and not (t=='spirit' and rules.count('undertaker')):marks.add(f.uid)
            if t=='present' and s.times_displayed>=12-(1000000 if rules.count('time_machine_essence') else 5*rules.count('time_machine')):marks.add(f.uid)
            if t=='dud' and s.times_displayed>=33:marks.add(f.uid)
            if t.startswith('matryoshka_doll_') and t!='matryoshka_doll_5' and s.times_displayed>=v[0]-(1000000 if rules.count('time_machine_essence') else 2*rules.count('time_machine')):marks.add(f.uid)
            if t=='bar_of_soap':
                generate(f,['bubble'],'soap')
                if s.times_coins_given>=2:marks.add(f.uid)
            if t=='king_midas':generate(f,['coin'],'midas')
            if t=='chicken' and {'chick','egg'}<={g.symbol.type for g in forms if g.pos==f.pos}:trigger_permanent('chicken_coop_essence')
            if t in RANDOM_SPAWN:
                for n,child in enumerate(RANDOM_SPAWN[t]):
                    if succeeds(f,n):generate(f,[child],f'random{n}')
            if t=='chick' and current[f.pos] is f and succeeds(f,0):
                transforms.append((f,'chicken'))
            if t=='egg' and current[f.pos] is f and succeeds(f,0):
                transforms.append((f,'chick'))
        normal_marks=marks.copy();coupled={}
        for pos in ORDER:
            g=current[pos]
            if g.symbol.type not in CHESTS|{'thief'}:continue
            keys=[f for f in forms if f.symbol.type in ({'banana_peel'} if g.symbol.type=='thief' else {'key','magic_key'}) and adjacent(f,g)]
            if keys:
                first=min(keys,key=lambda f:(ORDER.index(f.pos),f.uid))
                earlier=min((ORDER.index(f.pos) for f,food,_,_ in links if food is g),default=20)
                if g.uid not in marks or ORDER.index(first.pos)<earlier:
                    marks.update((first.uid,g.uid));coupled[g.uid]=first
            if g.symbol.type in CHESTS and (g.uid in marks or g.dead) and any(f.symbol.type=='magic_key' and adjacent(f,g) for f in forms):multiply(g,'magic_key',3)
        immune={uid for uid in marks if fp.indestructible(forms[uid].symbol.type)}
        for uid,key in coupled.items():
            if uid in immune or key.uid in immune:immune.update((uid,key.uid))
        marks.difference_update(immune);normal_marks.difference_update(immune)
        coupled={uid:key for uid,key in coupled.items() if uid not in immune}
        prevented={uid for uid in marks if not forms[uid].dead and protected(forms[uid])}
        for uid,key in coupled.items():
            if uid in prevented or key.uid in prevented:prevented.update((uid,key.uid))
        for uid in prevented:
            g=forms[uid]
            g.multipliers.pop('magic_key',None)
            if uid in blast_marks and g.symbol.type not in DESTROY_FOLLOWUP and not fp.has(9,g.symbol.type) and not (rules.count('shrine') and group(g,'organism')) and not any(a.symbol.type in consumers and a.symbol.type!='diver' and adjacent(a,g) for a in forms):continue
            # A prevented self-destruction without a destroyed=true follow-up
            # does not register dove growth. Neighbor consumers can register
            # that follow-up even when their later food-type predicate fails.
            if (g.symbol.type in ('bubble','chemical_seven','light_bulb','mine','bar_of_soap','midas_bomb') or g.symbol.type=='spirit' and rules.count('shrine_essence')) and not any(a.symbol.type in consumers and a.symbol.type!='diver' and adjacent(a,g) for a in forms):continue
            for dove in tuple(forms):
                key=('protect',uid)
                if dove.symbol.type=='dove' and adjacent(dove,g) and key not in dove.fired:
                    dove.fired.add(key);dove.symbol=replace(dove.symbol,permanent_bonus=dove.symbol.permanent_bonus+1)
        marks.difference_update(prevented);normal_marks.difference_update(prevented)
        coupled={uid:key for uid,key in coupled.items() if uid not in prevented}
        # A cell executes callbacks in registration order. An egg's own hatch
        # callback can precede an incoming consumer, but cannot undo a mark.
        transforms=[(f,t) for f,t in transforms if t=='empty' or f.uid not in marks or
                    (all(ORDER.index(a.pos)>ORDER.index(f.pos) for a,g,_,_ in links if g is f) and all(ORDER.index(a.pos)>ORDER.index(f.pos) for a,g in pan_sources if g is f))]
        batch=[];seen_marks=set();removed_batch=[]
        for p in ORDER:
            f=current[p]
            if f.uid not in normal_marks and f.uid not in coupled:continue
            for g in [f]+([coupled[f.uid]] if f.uid in coupled else []):
                if g.uid not in seen_marks and current[g.pos] is g and g.symbol.type!='empty' and not g.dead:
                    batch.append(g);seen_marks.add(g.uid)
        barrier=min((ORDER.index(f.pos) for f,t in transforms),default=20)
        # Reels.check_effects flushes a direct generator as soon as its callback
        # returns if no earlier destruction has been marked. Do not let a later
        # destruction make a cell available retroactively to that spawn.
        if queued and not bomb_wave:
            first=min(queued,key=lambda e:ORDER.index(e[0]))
            first_mark=min((ORDER.index(f.pos) for f in batch),default=20)
            own_first=forms[first[2]].symbol.type not in ('bar_of_soap','mine') and ORDER.index(first[0])==first_mark and all(ORDER.index(a.pos)>first_mark for a,g,_,_ in links if g.pos==first[0])
            if ORDER.index(first[0])<min(first_mark,barrier) or own_first and first_mark<barrier:
                chosen=first[2]
                for _,_,uid,key in queued:
                    if uid!=chosen:
                        forms[uid].fired.discard(key)
                queued[:]=[e for e in queued if e[2]==chosen]
                batch=[];transforms=[];barrier=20
        if transforms:
            for pos,_,uid,key in queued:
                if ORDER.index(pos)>barrier:forms[uid].fired.discard(key)
            queued[:]=[e for e in queued if ORDER.index(e[0])<=barrier]
            batch[:]=[f for f in batch if ORDER.index(f.pos)<=barrier]
            f,t=next((f,t) for f,t in transforms if ORDER.index(f.pos)==barrier)
            batch[:]=[g for g in batch if g is not f]
            if t=='empty':
                f.dead=True;f.removed=True
                history['removed'].append(f.symbol.type)
                fossil_diff+=int(group(f,'fossillikes'))
                removed_batch.append(f)
                emit('cleanup','remove_without_destroy',f.pos,f.pos,f.symbol.type)
                if f.symbol.type=='sand_dollar':bonus(f,'remove',10)
                if f.symbol.type=='jellyfish':resources['removals']+=1
                if f.symbol.type=='pufferfish':resources['rerolls']+=1
            blocked=set()
            if f.symbol.type=='seed' and t!='empty':
                remove_essence_bonus=False
                if seed_natural.get(f.uid) and f.uid<20:
                    blocked={g.uid for g in forms if g.uid<20 and ORDER.index(g.pos)>ORDER.index(f.pos) and g.symbol.type in BUFF_GROUPS and group(f,BUFF_GROUPS[g.symbol.type]) and any(h.symbol.type in ('rain','sun') and adjacent(h,f) and ORDER.index(f.pos)<ORDER.index(h.pos)<ORDER.index(g.pos) for h in forms)}
                    growers=[g for g in forms if g.uid<20 and adjacent(g,f) and g.symbol.type in ('rain','sun','farmer')]
                    remove_essence_bonus=bool(growers) and all(ORDER.index(g.pos)>ORDER.index(f.pos) for g in growers)
                if rules.count('watering_can') and seed_natural.get(f.uid):remove_essence_bonus=True
                if remove_essence_bonus:f.bonuses['item']-=20*rules.count('watering_can_essence')
                for essence in ('fertilizer_essence','watering_can_essence'):
                    if rules.count(essence):rules.consumed.add(essence)
            if f.symbol.type=='coal' and t=='diamond':rules.increment('time_machine_essence')
            current[f.pos]=birth(f.pos,t);current[f.pos].blocked_sources=blocked;changed=True;clumps_dirty=True
            counted=Counter(g.symbol.type for g in forms if g.symbol.type!='empty')
            for g in forms:g.counted=counted
            if t=='empty':
                # Restoring a removed replacement re-registers retained effects
                # on the cell itself. Its destroyed original form can satisfy
                # that callback, independently of adjacent food callbacks.
                for old in tuple(forms):
                    if old.pos!=f.pos or old is f or not old.dead or old.symbol.type not in consumers:continue
                    wanted,mode=consumers[old.symbol.type]
                    if not (old.symbol.type==wanted if mode=='fixed_type' else group(old,wanted)):continue
                    key=('removed_rebind_self',f.uid)
                    if key in old.fired:continue
                    old.fired.add(key)
                    vals=CATALOG['symbols'][old.symbol.type]['values']
                    amount=consumer_values.get(old.symbol.type,vals[3] if old.symbol.type=='robin_hood' else vals[0])
                    grant_reward(old,old,mode,amount)
            emit('transform','change_type',f.pos,f.pos,t)
        if batch:
            if bomb_wave:batch.sort(key=lambda f:f.pos)
            for f in batch:
                if f.symbol.type=='time_capsule':
                    capsule_history[f.uid]=history['destroyed']+[g.symbol.type for g in batch if ORDER.index(g.pos)<ORDER.index(f.pos)]
            snapshots.append(tuple(f.symbol for f in current))
            for f in batch:
                f.dead=True;f.death_wave=wave;dead_forms.append(f)
                if any(g is f for _,g in pan_sources):trigger_permanent('frying_pan_essence')
                for essence in rules.on_destruction(f.symbol):trigger_permanent(essence)
                if f.symbol.type in ('golem','frozen_fossil','present','matryoshka_doll_1','matryoshka_doll_2','matryoshka_doll_3','matryoshka_doll_4'):rules.increment('time_machine_essence')
                if group(f,'chest'):rules.increment('lockpick_essence')
                if f.symbol.type=='spirit':rules.increment('shrine_essence')
                if f.symbol.type=='comedian':trigger_permanent('dark_humor_essence')
                history['destroyed'].append(f.symbol.type)
                fossil_diff+=int(group(f,'fossillikes'))
                if fp.has(9,f.symbol.type):bonus(f,'fine_print_destroy',-10)
                if f.symbol.type in ('target','present'):bonus(f,'destroy',10)
                if f.symbol.type=='billionaire':bonus(f,'destroy',39)
                if group(f,'box') and rules.count('looting_glove'):multiply(f,'looting_glove',1.5**rules.count('looting_glove'))
                if group(f,'box') and rules.count('looting_glove_essence'):
                    multiply(f,'looting_glove_essence',3.5**rules.count('looting_glove_essence'));rules.consumed.add('looting_glove_essence')
                if f.symbol.type in CHESTS:bonus(f,'destroy',CATALOG['symbols'][f.symbol.type]['values'][0])
                if f.symbol.type=='thief':bonus(f,'destroy',f.symbol.times_displayed*4)
                if f.symbol.type=='gambler':bonus(f,'destroy',f.symbol.times_displayed*2)
                if f.symbol.type in VOIDS:bonus(f,'destroy',8)
                if f.symbol.type in CAPSULES and rules.count('capsule_machine_essence'):rules.consumed.add('capsule_machine_essence')
                if f.symbol.type in ITEM_GENERATORS-{'item_capsule'}:
                    item={'mine':'mining_pick','chemical_seven':'lucky_seven','hustler':'pool_ball'}[f.symbol.type]
                    if 'item_grant' not in f.fired:rules.add_item(item,cm if f.symbol.type=='hustler' else 1)
                    if f.symbol.type=='chemical_seven':bonus(f,'destroy',7)
                    if f.symbol.type=='hustler' and rules.count('capsule_machine_essence'):rules.consumed.add('capsule_machine_essence')
                current[f.pos]=birth(f.pos,'empty');emit('cleanup','remove',f.pos,f.pos,f.symbol.type)
            snapshots.append(tuple(f.symbol for f in current))
            changed=True
        registration={}
        for f in removed_batch+batch:
            for pos in (f.pos,*rules.adjacent(f.pos,NEIGHBORS)):registration.setdefault(pos,len(registration))
        recipients={}
        for f,g,mode,amount in sorted(links,key=lambda e:registration.get(e[0].pos,100+ORDER.index(e[0].pos))):
            if not g.dead:continue
            if f.symbol.type=='diver' and not g.removed or g.removed and f.symbol.type not in ('diver','archaeologist'):continue
            sig=(g.uid,f.symbol.type,mode);form=current[f.pos].symbol.type
            if recipients.setdefault(sig,form)!=form:
                reward_done.add((f.uid,g.uid));continue
            reward_done.add((f.uid,g.uid))
            if g in batch and g.symbol.type in ('urn','big_urn','tomb') and registration.get(g.pos,0)<registration.get(f.pos,0):
                pending_rewards.append((f,g,mode,amount))
            else:grant_reward(f,g,mode,amount)
        for dst,food,factor,key in dynamic:bonus(dst,('dynamic',key),factor*value(food))
        for f in sorted(forms,key=lambda f:(f.pos%5,f.pos//5,f.uid)):
            t=f.symbol.type
            if t=='spirit' and rules.count('shrine_essence') and f.symbol.times_coins_given>=3 and not rules.count('undertaker'):
                child=group_child(f,'organism','reincarnation')
                if child:generate(f,[child],'reincarnation')
            if not f.dead:continue
            if fp.no_effect(t):continue
            if f.removed:
                if t=='oyster':generate(f,['pearl'],'remove_generate')
                continue
            for item,g in (('void_party','void'),('mobius_strip','box')):
                key='respawn_'+item
                if rules.count(item) and group(f,g) and key not in f.fired and rules.active[item].saved_value+sum(e[3]==key for e in queued)<CATALOG['items'][item]['values'][1] and item_succeeds(f,item,0):generate(f,[t],key)
            if group(f,'organism') and rules.count('shrine'):
                # Capsules other than hustler consume the machine essence in
                # their post-cleanup callback. That refreshes item callbacks
                # before a later destroyed cell registers its own generator.
                if rules.count('capsule_machine_essence') and any(g.death_wave==f.death_wave and g.dead and g.symbol.type in CAPSULES|{'item_capsule','buffing_powder','rarity_capsule','time_capsule'} and ORDER.index(g.pos)<ORDER.index(f.pos) for g in forms):
                    f.fired.add('early_shrine')
                # An earlier destroyed cell also re-registers adjacent arrows.
                # Their outgoing callbacks reach this cell before its own
                # cleanup callback, retaining the same item replay on refill.
                if any(g.dead and g.death_wave==f.death_wave and ORDER.index(g.pos)<ORDER.index(f.pos) and any(a.uid in arrow_dirs and adjacent(a,g) and f.pos in ray_targets(a.pos,arrow_dirs[a.uid]) for a in forms) for g in forms):
                    f.fired.add('arrow_shrine')
                generate(f,['spirit']*rules.count('shrine'),'shrine')
            if t=='egg' and (rules.count('frying_pan') or rules.count('frying_pan_essence')):generate(f,['omelette']*(rules.count('frying_pan')+int(bool(rules.count('frying_pan_essence')))),'frying_pan')
            if t=='banana':generate(f,['banana_peel'],'destroy_generate')
            if t=='peach':generate(f,['seed'],'destroy_generate')
            if t=='pinata':generate(f,['candy']*7,'destroy_generate')
            if t=='golem':generate(f,['ore']*5,'destroy_generate')
            if t=='frozen_fossil':generate(f,['eldritch_beast'],'destroy_generate')
            if t=='time_capsule' and 'destroy_generate' not in f.fired:
                pool=[t for t in capsule_history[f.uid] if t!='time_capsule' and 'time_capsule_effects' not in GROUPS[t] and CATALOG['symbols'][t]['rarity'] is not None and (t!='highlander' or not any(g.symbol.type=='highlander' for g in current))]
                children=[rng.choice(pool) if group_choice is None else sorted(pool)[group_choice%len(pool)] for _ in range(cm)] if pool else []
                generate(f,children,'destroy_generate')
                if rules.count('capsule_machine_essence'):rules.consumed.add('capsule_machine_essence')
            if t in ('ore','big_ore'):
                if rules.count('x_ray_machine_essence'):rules.consumed.add('x_ray_machine_essence')
                children=[group_child(f,'gem',('gem',n),'very_rare' if rules.count('x_ray_machine_essence') else 'rare' if rules.count('x_ray_machine') else None) for n in range(2 if t=='big_ore' else 1)]
                generate(f,[t for t in children if t],'destroy_generate')
            if t=='coconut':generate(f,['coconut_half']*2,'destroy_generate')
            if t in ('urn','big_urn','tomb'):
                factor=2**(int(bool(rules.count('grave_robber_essence')))+rules.persistent['destroyed_types'].count('grave_robber_essence'))
                generate(f,['spirit']*(({'urn':1,'big_urn':2,'tomb':4}[t])*factor+int(fp.has(11,t))),'destroy_generate')
                if rules.count('grave_robber_essence'):rules.consumed.add('grave_robber_essence')
            if t=='moon':generate(f,['cheese']*3,'destroy_generate')
            if t.startswith('matryoshka_doll_') and t!='matryoshka_doll_5':generate(f,[f'matryoshka_doll_{int(t[-1])+1}'],'destroy_generate')
        for item,children in rules.spin_spawns(len(dead_forms)):
            generate(forms[0],children,('item',item,wave))
        if queued and not any(f.dead and f.symbol.type=='midas_bomb' and 'explode' not in f.fired for f in forms):
            # Monkey-food destruction generators lack the usual tbd=false
            # guard, so they enqueue during the initial pass, alongside direct
            # generators. Urns/dolls enqueue only after destruction cleanup.
            changed=True
            queued.sort(key=lambda e:(queue_epochs[e[2],e[3]],-1*int(isinstance(e[3],tuple) and e[3][0]=='item')+2*int(e[3]=='shrine' and 'early_shrine' not in forms[e[2]].fired or e[3]=='remove_generate' or isinstance(e[3],str) and e[3].startswith('respawn_'))+int(e[3]=='destroy_generate' and forms[e[2]].symbol.type not in {'banana','coconut','ore','big_ore','time_capsule'}),e[0]%5,e[0]//5,e[2]))
            for source,t,uid,key in queued:
                generated_count+=1
                rules.on_added_during_spin(t)
                if isinstance(key,str) and key.startswith('respawn_'):rules.increment(key.removeprefix('respawn_'),consume=False)
                if not isinstance(key,tuple) and ('spawner0' in GROUPS[forms[uid].symbol.type] or forms[uid].symbol.type=='rabbit'):rules.increment('conveyor_belt_essence')
                empties=[f.pos for f in current if f.symbol.type=='empty']
                if not empties:overflow.append(apply_bonuses(Symbol(t),rules.persistent['bonuses']));emit('generate','overflow',source,-1,t);continue
                if specified:
                    try:pos=next(placements)
                    except StopIteration:raise ValueError('Spawn placement sequence exhausted')
                    if pos not in empties:raise ValueError(f'Spawn target {pos} is not empty')
                else:
                    col=rng.choice(sorted({p%5 for p in empties}));pos=rng.choice([p for p in empties if p%5==col])
                flush_rewards(pos)
                current[pos]=birth(pos,t);emit('generate','place',source,pos,t);changed=True
                # The oyster's ordinary spawn precedes the incoming diver
                # reward. A pearl placed into that same removed cell shares
                # the pending removal callback; the later removal does not
                # grant a second reward for this replacement form.
                origin=forms[uid]
                if key=='random0' and origin.symbol.type=='oyster' and origin.removed and pos==origin.pos:
                    for collector in forms:
                        if collector.symbol.type=='diver' and (collector.uid,origin.uid) in reward_done:
                            reward_done.add((collector.uid,current[pos].uid))
                rebind_old_callback(pos)
                for old in tuple(forms):
                    if old.pos==pos and old.dead and {'early_shrine','arrow_shrine'} & old.fired and not (uid==old.uid and key=='shrine'):
                        generate(old,['spirit']*rules.count('shrine'),'shrine_rebind')
            rules.on_generated(generated_count)
            queued.clear()
            snapshots.append(tuple(f.symbol for f in current))
        flush_rewards()
        if not changed:break
    else:raise RuntimeError('Generation chain exceeded bounded progress limit')
    payouts=[0]*20
    for f in forms:payouts[f.pos]+=value(f)
    ordinary=payouts.copy()
    for pos,f in enumerate(current):
        if f.wildcard:
            copied=max([0]+[ordinary[j] for j in rules.adjacent(pos,NEIGHBORS) if not current[j].wildcard])
            payouts[pos]=sum(value(g,copied if g is f else 0) for g in forms if g.pos==pos)
    board_after=[]
    for i,f in enumerate(current):board_after.append(replace(f.symbol,times_coins_given=f.symbol.times_coins_given+int(payouts[i]>0)))
    # Item lifecycle advances once for the whole spin. More complete temporal
    # predicates are migrated with their respective item families.
    before=snapshots[0] if snapshots else tuple(f.symbol for f in current)
    snapshots.append(tuple(f.symbol for f in current))
    inventory_counts=Counter((s.type if hasattr(s,'type') else s['type'] if isinstance(s,dict) else s) for s in (context or {}).get('inventory',initial))
    inventory_counts.subtract(s.type for s in initial if s.type!='empty')
    inventory_counts.update(s.type for s in board_after if s.type!='empty')
    inventory_counts.update(s.type for s in overflow)
    inventory_counts.pop('empty',None)
    item_income,item_states,item_resources=rules.finish(before,{f.pos for f in dead_forms},payouts,NEIGHBORS,boards=snapshots,destruction_count=len(dead_forms),destroyed_symbols=[f.symbol for f in dead_forms],generated_count=generated_count,pre_credits=pre_credits,history=history,inventory_counts=inventory_counts)
    for k,n in item_resources.items():resources[k]+=n
    forced.extend(rules.forced_rarities)
    rarity=3**rules.count('lucky_carrot')*5**rules.count('golden_carrot')*2.5**rules.persistent['destroyed_items'].count('lucky_cat_essence')
    for f in forms:
        if f.symbol.type=='cat' and rules.count('lucky_cat'):rarity*=1.3*rules.count('lucky_cat')
        if f.symbol.type=='shiny_pebble':rarity*=1.1
        if f.symbol.type=='rabbit_fluff':rarity*=1.2
        if f.symbol.type=='hex_of_tedium' and not rules.hex_suppressed():rarity*=.7
    # Item destruction callbacks add these after the payout pass. They occupy
    # empty cells but neither spin nor execute symbol callbacks this turn.
    for t in rules.after_spin_symbols:
        child=apply_bonuses(Symbol(t),rules.persistent['bonuses'])
        empties=[p for p,s in enumerate(board_after) if s.type=='empty']
        if not empties:
            overflow.append(child);emit('generate','overflow',-1,-1,t);continue
        if specified:
            try:pos=next(placements)
            except StopIteration:raise ValueError('Spawn placement sequence exhausted')
            if pos not in empties:raise ValueError(f'Spawn target {pos} is not empty')
        else:
            col=rng.choice(sorted({p%5 for p in empties}));pos=rng.choice([p for p in empties if p%5==col])
        board_after[pos]=child;emit('generate','place',-1,pos,t)
    if fp.has(23):rarity/=2.5
    result=Settlement(sum(payouts)+item_income,tuple(board_after),tuple(payouts),tuple(events),item_states,resources,item_income,tuple(forced),{f.pos:arrow_dirs[f.uid] for f in forms if f.uid in arrow_dirs},rarity)
    result.generated=tuple(overflow)
    result.pending_choices=tuple(rules.pending_choices)
    result.extra_spins=rules.extra_spins
    result.history=history
    result.draft_effect=draft_effect
    result.persistent=rules.persistent
    result.new_bonuses=tuple(rules.new_bonuses)
    return result

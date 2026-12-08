"""Cheap per-action structural features; simulator callbacks for immediate rewards only."""
from collections import Counter
from copy import deepcopy
import math
import numpy as np
from pure_relations import *
from pure_items import Item, ItemRules, DATA, FIXED
from pure_logic import Symbol, UnsupportedRule
from pure_persistent import apply_bonuses
from pure_actions import spend_trigger, symbol_added
from pure_fine_print import FinePrint

INDEX={k:i for i,k in enumerate(FEATURES)}
AUDIT=audit()
RAW={'other_display_probability_delta','luck_log_delta'}
TRANSFORM=np.array([f not in RAW for f in FEATURES])
FLAG_ITEMS=names('zaroffs_contract dwarven_anvil dark_humor fifth_ace ninja_and_mouse ninja_and_mouse_essence turtle_and_rabbit_essence shedding_season shedding_season_essence frying_pan frying_pan_essence')
TIMERS={'coal':20,'golem':CATALOG['symbols']['golem']['values'][0],'frozen_fossil':CATALOG['symbols']['frozen_fossil']['values'][0],'present':12,'dud':33}
TIMERS.update({f'matryoshka_doll_{i}':CATALOG['symbols'][f'matryoshka_doll_{i}']['values'][0] for i in range(1,5)})
for t in ('rabbit','wine'):TIMERS[t]=CATALOG['symbols'][t]['values'][1]

ITEM_DRAFT=names('lucky_carrot golden_carrot lucky_carrot_essence golden_carrot_essence lucky_cat lucky_cat_essence fertilizer fertilizer_essence x_ray_machine x_ray_machine_essence compost_heap')
SYMBOL_DRAFT=names('rarity_capsule tedium_capsule hex_of_emptiness hex_of_hoarding item_capsule essence_capsule')
TRIGGER_PAYOUT={'lucky_capsule':10,'tedium_capsule':5,'chemical_seven':7,'target':10,'present':10,'billionaire':39,**{x:8 for x in VOIDS},**{x:CATALOG['symbols'][x]['values'][0] for x in CHESTS}}

def candidate_features(obs):
    symbols=obs['symbols'];counts=Counter(s['type'] for s in symbols);n=len(symbols)
    owned={i['type']:i for i in obs['items'] if not i.get('disabled',False)}
    items=[Item.parse(i) for i in obs['items']];persistent=obs['persistent']
    fp=FinePrint(obs['boss']['fine_print']);disabled={t for t in counts if fp.no_effect(t)}
    active_counts=Counter({t:c for t,c in counts.items() if t not in disabled})
    flags=owned.keys() & (FLAG_ITEMS|{'copycat'})
    if 'copycat_essence' in persistent.get('destroyed_types',[]):flags=flags|{'copycat'}
    outgoing,incoming=tables(tuple(sorted(flags)))
    consume,buff,grow,support,spawn,harm,protect=outgoing
    ic,ib,ig,isu,isp,ih,ip=incoming
    # Historical resurrection and persistent transformations use only visible state.
    if counts['time_capsule'] or any(c['type']=='time_capsule' for c in obs['cards']):
        spawn=dict(spawn);spawn['time_capsule']=frozenset(t for t in obs['history']['destroyed'] if t!='time_capsule' and 'time_capsule_effects' not in GROUPS[t] and CATALOG['symbols'][t]['rarity'] is not None)
    counts['empty']=max(0,20-n)
    values=np.zeros((len(obs['actions']),len(FEATURES)),np.float32);masks=np.zeros_like(values,dtype=bool)
    cards={c['slot']:c for c in obs['cards']};cache={};add_cache={};spend_cache={};totals_cache={}
    rules=ItemRules(items,UnsupportedRule,persistent,dict(fine_print=obs['boss']['fine_print']))
    def item_count(t):return owned.get(t,{}).get('count',0)
    def spend(kind):
        if kind not in spend_cache:
            event={'remove':'spend_removal_token','reroll':'spend_reroll_token','skip':'skip'}[kind]
            pepper={'remove':'gray_pepper','reroll':'lime_pepper','skip':'pink_pepper'}[kind]
            spend_cache[kind]=spend_trigger(items,deepcopy(persistent) if pepper+'_essence' in owned else persistent,event)[1] if pepper in owned or pepper+'_essence' in owned else 0
        return spend_cache[kind]
    def added(t):
        if t not in add_cache:
            _,cash,resources=symbol_added(list(items),deepcopy(persistent),[t]);add_cache[t]=(cash,resources)
        return add_cache[t]
    def intrinsic(s):
        bonuses=[0];multipliers=[1];rules.modify([s],bonuses,multipliers)
        b,m=fp.modifiers(s.type,CATALOG['symbols'][s.type]['rarity'])
        value=float(CATALOG['symbols'][s.type]['value'])+s.permanent_bonus+bonuses[0]+b
        if value<0:value+=item_count('tax_evasion')
        return value if value<0 else math.floor(value*s.permanent_multiplier*m*multipliers[0]+.5)
    for i,label in enumerate(obs['actions']):
        kind,_,index=label.partition(':');v=values[i];mask=masks[i]
        def put(key,value):v[INDEX[key]]=value;mask[INDEX[key]]=True
        for key in ('remove','pick','reroll','skip'):put('is_'+key,kind==key)
        if kind not in ('pick','remove','skip','reroll'):continue
        cash=spend(kind) if kind in ('remove','skip','reroll') else 0
        put('immediate_coins',cash);put('reroll_delta',-obs['decision_context']['token_costs']['reroll'] if kind=='reroll' else 0)
        put('removal_delta',-obs['decision_context']['token_costs']['removal'] if kind=='remove' else 0);put('essence_delta',0)
        if kind not in ('pick','remove'):continue
        is_symbol=kind=='remove' or obs['decision_context']['offer_kind']=='symbols'
        t=symbols[int(index)]['type'] if kind=='remove' else cards[int(index)]['type']
        if not is_symbol:
            put('item_symbol_partners',sum(counts[x] for x in ITEM_TARGETS.get(t,())))
            put('global_event_item',t in GLOBAL_ITEMS)
            put('item_item_partners',sum(item_count(x) for x in owned if x.endswith('_essence')) if t in ('popsicle','popsicle_essence') else item_count('popsicle')+item_count('popsicle_essence') if t.endswith('_essence') else sum(item_count(x) for x in owned if 'pepper' in DATA[x]['groups']) if t.startswith('chili_powder') else item_count(t))
            if t in PERMANENT_ESSENCES or t=='lucky_cat_essence':
                threshold=DATA[t]['values'][0];count=sum(counts[x] for x in ITEM_TARGETS[t])
                put('item_trigger_progress',min(1,count/max(1,threshold)))
                # Necessary inventory count, not a claim of board adjacency.
                put('item_trigger_ready',count>=threshold)
            if t in FIXED:put('intrinsic_payout',DATA[t]['values'][0])
            if t in ('lucky_carrot','golden_carrot'):put('luck_log_delta',math.log(3 if t=='lucky_carrot' else 5))
            put('draft_modifier',t in ITEM_DRAFT)
            continue
        # No caching by type alone: permanent growth and timers differ by instance.
        s=Symbol.parse(symbols[int(index)]) if kind=='remove' else apply_bonuses(Symbol(t),persistent['bonuses'])
        key=(kind,s)
        if key in cache:
            j=cache[key];values[i]=values[j];masks[i]=masks[j];continue
        cache[key]=i
        removing=kind=='remove';no_effect=fp.no_effect(t)
        def total(ts,source=False):
            c=active_counts if source else counts
            key=(ts,source)
            if key not in totals_cache:totals_cache[key]=sum(c[x] for x in ts)
            return totals_cache[key]-int(removing and t in ts and (not source or t not in disabled))
        edible=frozenset(x for x in consume.get(t,()) if fp.removable(x)) if t=='diver' else frozenset(x for x in consume.get(t,()) if not fp.indestructible(x))
        eaters=frozenset(x for x in ic[t] if fp.removable(t) if x=='diver')|frozenset(x for x in ic[t] if x!='diver' and not fp.indestructible(t))
        relations={'consume_targets':0 if no_effect else total(edible),'consumers':total(eaters,True),
            'buff_targets':0 if no_effect else total(buff.get(t,())),'buff_sources':total(ib[t],True),
            'growth_targets':0 if no_effect else total(grow.get(t,())),'growth_sources':total(ig[t],True),
            'support_targets':0 if no_effect else total(support.get(t,())),'support_sources':total(isu[t],True),
            'producer_sources':total(isp[t],True),'harm_targets':0 if no_effect else total(harm.get(t,())),
            'harm_sources':total(ih[t],True),'protection_targets':0 if no_effect else total(protect.get(t,())),
            'protectors':total(ip[t],True),'same_type_others':counts[t]-int(removing),
            'item_partners':sum(item_count(item) for item in owned if t in ITEM_TARGETS.get(item,())),
            'no_effect':no_effect,'cannot_destroy':fp.indestructible(t),'self_expiring':t in SELF_DESTRUCT}
        children=spawn.get(t,());partners=frozenset().union(*(ic[c]|ib[c]|isu[c] for c in children)) if children else frozenset()
        relations['spawn_consumers']=0 if no_effect else total(partners,True)
        relations['generated_partner_types']=sum(active_counts[x]>0 for x in partners)
        for k,x in relations.items():put(k,x)
        delta=-int(t!='oyster') if removing else 1
        put('inventory_delta',delta);put('empty_delta',max(0,20-n-delta)-max(0,20-n));put('overflow_delta',max(0,n+delta-20)-max(0,n-20));put('dud_delta',delta*int(t=='dud'))
        put('other_display_probability_delta',min(1,20/max(1,n+delta))-min(1,20/max(1,n)))
        payout=intrinsic(s);put('intrinsic_payout',payout)
        if removing:
            replacement=intrinsic(apply_bonuses(Symbol('pearl'),persistent['bonuses'])) if t=='oyster' else 0
            put('removal_intrinsic_delta',replacement-payout)
        if t in TIMERS:
            limit=TIMERS[t]
            if t in ('coal','present','frozen_fossil'):limit-=5*item_count('time_machine')
            elif t=='golem' or t.startswith('matryoshka_doll_'):limit-=2*item_count('time_machine')
            if t=='frozen_fossil':limit-=CATALOG['symbols'][t]['values'][1]*sum('fossillikes' in GROUPS[x] for seq in obs['history'].values() for x in seq)
            if 'time_machine_essence' in owned and t not in ('rabbit','wine','dud'):limit=0
            put('growth_remaining',max(0,limit-s.times_displayed))
        elif t in ('bubble','spirit','bar_of_soap','mine'):
            put('growth_remaining',max(0,({'bubble':2,'spirit':3,'bar_of_soap':2,'mine':CATALOG['symbols']['mine']['values'][0]-1}[t])-s.times_coins_given))
        elif t=='light_bulb':put('growth_remaining',max(0,CATALOG['symbols'][t]['values'][1]-s.saved_value))
        trigger=TRIGGER_PAYOUT
        if t in trigger:put('trigger_payout',trigger[t]*(2**item_count('capsule_machine')*3**item_count('capsule_machine_essence') if t in ('lucky_capsule','tedium_capsule') else 1))
        elif t in ('thief','gambler'):put('trigger_payout',s.times_displayed*(4 if t=='thief' else 2))
        if not removing or t=='oyster':
            extra,rs=added('pearl' if removing else t);put('immediate_coins',cash+extra)
            for k,x in rs.items():put({'rerolls':'reroll_delta','removals':'removal_delta','essences':'essence_delta'}[k],v[INDEX[{'rerolls':'reroll_delta','removals':'removal_delta','essences':'essence_delta'}[k]]]+x)
        if removing and t=='sand_dollar':put('immediate_coins',cash+CATALOG['symbols'][t]['values'][0])
        if removing and t in ('jellyfish','pufferfish'):
            k='removal_delta' if t=='jellyfish' else 'reroll_delta';put(k,v[INDEX[k]]+CATALOG['symbols'][t]['values'][0])
        luck=math.log(1.1) if t=='shiny_pebble' else math.log(1.2) if t=='rabbit_fluff' else math.log(1.3*item_count('lucky_cat')) if t=='cat' and item_count('lucky_cat') else math.log(.7) if t=='hex_of_tedium' and not rules.hex_suppressed() else 0
        put('luck_log_delta',luck*(-1 if removing else 1));put('draft_modifier',t in SYMBOL_DRAFT)
    values[:,TRANSFORM]=np.sign(values[:,TRANSFORM])*np.log1p(np.abs(values[:,TRANSFORM]))
    if not np.isfinite(values).all():raise ValueError('Nonfinite relation feature')
    return values,masks

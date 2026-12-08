"""Explicit item settlement handlers. Catalog presence is NOT rule support."""
from collections import Counter
from dataclasses import dataclass, replace
import json
from copy import deepcopy
from pathlib import Path

CATALOG = json.loads(Path(__file__).with_name('item-catalog.json').read_text(encoding='utf8'))
DATA = CATALOG['items']
GROUPS = {k:set(v['groups']) for k,v in CATALOG['symbols'].items()}
PEPPERS = {'red_pepper','green_pepper','blue_pepper','yellow_pepper','purple_pepper','cyan_pepper'}
FIXED = {'pool_ball','horseshoe','bowling_ball','four_leaf_clover'}
GROUP_ADD = {'cleaning_rag':'gem','fruit_basket':'fruit','ritual_candle':'fossillikes',
             'anthropology_degree':'human','kyle_the_kernite':'kyle'}
TYPE_ADD = {'quigley_the_wolf':'wolf','pizza_the_cat':'cat','rain_cloud':'rain','lemon':'empty'}
GROUP_ADD['chicken_coop']='chickenstuff'
GROUP_ADD.update(happy_hour='booze',birdhouse='bird')
GROUP_ADD['holy_water']='hex'
TYPE_MULTI={'wanted_poster':'thief','maxwell_the_bear':'bear','dwarven_anvil':'dwarf','oswald_the_monkey':'monkey'}
GROUP_MULTI={'jackolantern':'halloween'}
SUPPORTED = (FIXED | PEPPERS | set(GROUP_ADD) | set(TYPE_ADD) |
             {'coffee_essence','guillotine_essence','devils_deal_essence','booster_pack_essence','treasure_map_essence','bag_of_holding','bag_of_holding_essence','chili_powder','chili_powder_essence','frozen_pizza','brown_pepper_essence','frozen_pizza_essence','shattered_mirror_essence','symbol_bomb_small_essence','symbol_bomb_big_essence','symbol_bomb_very_big_essence','symbol_bomb_quantum_essence','symbol_bomb_quantum','lunchbox_essence','adoption_papers_essence','reroll','reroll_essence','void_party','mobius_strip','lefty_the_rabbit','compost_heap','compost_heap_essence','frying_pan','frying_pan_essence','shedding_season','shedding_season_essence','conveyor_belt_essence','shrine_essence','clear_sky_essence','grave_robber_essence','lucky_seven_essence','zaroffs_contract','zaroffs_contract_essence','gray_pepper','gray_pepper_essence','lime_pepper','lime_pepper_essence','pink_pepper','pink_pepper_essence','lockpick','lockpick_essence','grave_robber','shrine','time_machine_essence','tax_evasion_essence','lefty_the_rabbit_essence','ninja_and_mouse_essence','wanted_poster_essence','checkered_flag_essence','lucky_dice_essence','turtle_and_rabbit','turtle_and_rabbit_essence','wanted_poster','guillotine','looting_glove_essence','rusty_gear','rusty_gear_essence','quigley_the_wolf_essence','sunglasses','sunglasses_essence','void_portal','void_portal_essence','ancient_lizard_blade','ancient_lizard_blade_essence','watering_can','watering_can_essence','fertilizer_essence','x_ray_machine_essence','fifth_ace_essence','mining_pick_essence','egg_carton','fish_bowl','coin_on_a_string','lint_roller','egg_carton_essence','fish_bowl_essence','coin_on_a_string_essence','lint_roller_essence','flush_essence','barrel_o_dwarves_essence','happy_hour_essence','void_party_essence','mobius_strip_essence','dark_humor','dark_humor_essence','quigley_the_wolf','brown_pepper','pizza_the_cat_essence','maxwell_the_bear_essence','oswald_the_monkey_essence','dwarven_anvil_essence','jackolantern_essence','rain_cloud_essence','chicken_coop_essence','cursed_katana_essence','ricky_the_banana_essence','kyle_the_kernite_essence','birdhouse_essence','recycling_essence','dishwasher_essence','cardboard_box_essence','ricky_the_banana','looting_glove','telescope_essence','protractor_essence','black_cat_essence','ritual_candle_essence','holy_water_essence','blue_suits_essence','red_suits_essence','anthropology_degree_essence','lucky_cat_essence','popsicle','popsicle_essence','cleaning_rag_essence','fruit_basket_essence','goldilocks_essence','undertaker_essence','triple_coins_essence','nori_the_rabbit_essence'} |
             {'triple_coins','black_cat','time_machine','undertaker','tax_evasion',
              'piggy_bank','swear_jar','white_pepper','black_pepper','shattered_mirror',
              'dishwasher','cardboard_box','recycling','clear_sky','telescope','protractor',
              'ninja_and_mouse','cursed_katana'} |
             {'checkered_flag','conveyor_belt','nori_the_rabbit','fifth_ace','flush','lucky_dice','fertilizer','x_ray_machine','mining_pick','lucky_seven'} | set(TYPE_MULTI) | set(GROUP_MULTI) |
             {'quiver','quiver_essence','capsule_machine','capsule_machine_essence'} |
             {'lucky_cat','lucky_carrot','golden_carrot','lucky_carrot_essence','golden_carrot_essence'} |
             {t+'_essence' for t in FIXED|PEPPERS|{'piggy_bank','swear_jar','white_pepper','black_pepper','lemon'}})


# Explicit newly ported control/passive rules; catalog membership alone is insufficient.
SUPPORTED.update({'adoption_papers','barrel_o_dwarves','blue_suits','booster_pack','coffee',
 'comfy_pillow','comfy_pillow_essence','copycat','copycat_essence','credit_card','credit_card_essence',
 'devils_deal','goldilocks','lunchbox','oil_can','oil_can_essence','red_suits','swapping_device',
 'swapping_device_essence','symbol_bomb_big','symbol_bomb_small','symbol_bomb_very_big','treasure_map'})

@dataclass(frozen=True)
class Item:
    type: str
    count: int = 1
    saved_value: int = 0
    disabled: bool = False
    destroy_counters: int = 0

    @classmethod
    def parse(cls, value):
        return value if isinstance(value, cls) else cls(value) if isinstance(value, str) else cls(**value)


class ItemRules:
    def __init__(self, items, unsupported, persistent=None, context=None):
        self.persistent=deepcopy(persistent or dict(bonuses=[],destroyed_items=[]))
        self.persistent.setdefault('bonuses',[])
        self.persistent.setdefault('destroyed_items',[])
        self.persistent.setdefault('destroyed_types',list(self.persistent['destroyed_items']))
        self.context=deepcopy(context or {})
        from pure_fine_print import FinePrint
        self.fine_print=FinePrint(self.context.get('fine_print',[]))
        self.new_bonuses=[]
        self.generated_value=0
        self.generated_essence_value=0
        self.items = [Item.parse(i) for i in items]
        self.persistent.setdefault('pepper_acquisitions',sum('pepper' in DATA[i.type]['groups'] for i in self.items if i.type in DATA))
        self.context['persistent']=self.persistent
        if len({i.type for i in self.items}) != len(self.items):
            raise ValueError('Group duplicate items using count, preserving acquisition order')
        for i in self.items:
            from pure_draft import EXCLUDED_ITEMS
            if i.type not in SUPPORTED and not (i.disabled and i.type in EXCLUDED_ITEMS):
                raise unsupported(f'Item {i.type}: not yet ported; see item-coverage.json')
            if type(i.count) is not int or i.count < 1 or type(i.saved_value) is not int or i.saved_value < 0:
                raise ValueError('Item count must be positive; saved_value must be nonnegative integers')
            if type(i.destroy_counters) is not int or i.destroy_counters < 0 or type(i.disabled) is not bool:
                raise ValueError('Invalid item lifecycle state')
        self.active = {i.type:i for i in self.items if not i.disabled}
        self.consumed = set()
        self.resources = dict(rerolls=0,removals=0,essences=0)
        self.forced_rarities=[]
        self.after_spin_symbols=[]
        self.extra_spins=0
        self.pending_choices=[]
        self.spawn_events=set()
        self.compost_seen=0

    def activate_permanent(self,cells):
        from pure_persistent import PERMANENT_ESSENCES
        added=[]
        for item in self.items:
            if item.disabled or item.type in self.consumed or item.type not in PERMANENT_ESSENCES:continue
            key,targets,kind=PERMANENT_ESSENCES[item.type];v=DATA[item.type]['values']
            count=sum(s.type in targets if key=='type' else any(t in GROUPS[s.type] for t in targets) for s in cells)
            if item.type in ('quigley_the_wolf_essence','copycat_essence'):
                from pure_logic import NEIGHBORS
                from pure_clumps import components
                count=max(map(len,components(cells,lambda n:self.adjacent(n,NEIGHBORS),lambda s:s.type in (('cat',) if item.type=='copycat_essence' else ('dog','wolf')),lambda a,b:True)),default=0)
            if item.type=='birdhouse_essence':
                from pure_logic import NEIGHBORS
                remaining={n for n,s in enumerate(cells) if 'bird' in GROUPS[s.type]};count=0
                while remaining:
                    stack=[remaining.pop()];size=0
                    while stack:
                        n=stack.pop();size+=1
                        for j in self.adjacent(n,NEIGHBORS):
                            if j in remaining:remaining.remove(j);stack.append(j)
                    count=max(count,size)
            if count<v[0]:continue
            self.consumed.add(item.type)
            added.extend({key:t,kind:v[1]} for t in targets for _ in range(item.count))
        self.persistent['bonuses'].extend(added);self.new_bonuses.extend(added)
        cat=self.active.get('lucky_cat_essence')
        if cat and sum(s.type=='cat' for s in cells)>=DATA[cat.type]['values'][0]:self.consumed.add(cat.type)
        return added

    def trigger_permanent(self,t):
        from pure_persistent import EVENT_ESSENCES,DESTRUCTION_ESSENCES
        if not self.count(t) or t in self.consumed:return []
        self.consumed.add(t)
        key,targets,kind=EVENT_ESSENCES[t]
        added=[{key:target,kind:DATA[t]['values'][int(t in DESTRUCTION_ESSENCES)]} for target in targets for _ in range(self.count(t))]
        self.persistent['bonuses'].extend(added);self.new_bonuses.extend(added)
        return added

    def on_generated(self,total):
        if self.generated_value<total:self.generated_value=total*self.count('brown_pepper')

    def on_added_during_spin(self,t):
        if self.count('brown_pepper_essence'):
            self.generated_essence_value+=DATA['brown_pepper_essence']['values'][0]
            self.consumed.add('brown_pepper_essence')
        for item,g in (('lunchbox_essence','food'),('adoption_papers_essence','animal')):
            if g in GROUPS[t]:self.increment(item)

    def on_destruction(self,symbol):
        from pure_persistent import DESTRUCTION_ESSENCES
        triggered=[]
        for index,item in enumerate(self.items):
            if item.disabled or item.type in self.consumed or item.type not in DESTRUCTION_ESSENCES:continue
            if DESTRUCTION_ESSENCES[item.type] not in GROUPS[symbol.type]:continue
            item=replace(item,saved_value=item.saved_value+1)
            self.items[index]=item;self.active[item.type]=item
            if item.saved_value>=DATA[item.type]['values'][0]:triggered.append(item.type)
        return triggered

    def spin_spawns(self,destructions):
        result=[]
        item=self.active.get('lefty_the_rabbit')
        if item and 'lefty_the_rabbit' not in self.spawn_events:
            self.spawn_events.add(item.type)
            saved=item.saved_value+1;cycles,saved=divmod(saved,DATA[item.type]['values'][0])
            updated=replace(item,saved_value=saved);self.items[self.items.index(item)]=updated;self.active[item.type]=updated
            if cycles:result.append((item.type,['rabbit_fluff']*cycles*item.count))
        item=self.active.get('compost_heap')
        if item:
            saved=item.saved_value+destructions-self.compost_seen
            cycles,saved=divmod(saved,DATA[item.type]['values'][0])
            updated=replace(item,saved_value=saved);self.items[self.items.index(item)]=updated;self.active[item.type]=updated
            if cycles:result.append((item.type,['seed']*cycles*item.count))
        self.compost_seen=destructions
        item=self.active.get('compost_heap_essence')
        if item and item.type not in self.consumed and destructions>=DATA[item.type]['values'][1]:
            self.consumed.add(item.type);result.append((item.type,['watermelon']*DATA[item.type]['values'][0]*item.count))
        return result

    def increment(self,t,amount=1,consume=True):
        if not self.count(t):return
        item=self.active[t];updated=replace(item,saved_value=item.saved_value+amount)
        self.items[self.items.index(item)]=updated;self.active[t]=updated
        if consume and updated.saved_value>=DATA[t]['values'][2 if t=='reroll_essence' else 0]:self.consumed.add(t)

    def add_item(self,t,count=1):
        for _ in range(count):self.items=acquire_item(self.items,t,self.context)
        self.active={i.type:i for i in self.items if not i.disabled}

    def hex_suppressed(self):
        return self.count('holy_water') or 'holy_water_essence' in self.persistent['destroyed_types'] or any(i.type=='holy_water_essence' and i.count==1 and i.destroy_counters<=1 for i in self.items if i.type in self.consumed)

    def count(self, t):
        return self.active[t].count if t in self.active and not (t=='guillotine' and self.fine_print.has(18)) else 0

    def adjacent(self, index, neighbors):
        near=tuple(j for j in neighbors[index] if j%5!=index%5) if self.fine_print.has(22) else tuple(neighbors[index])
        telescope = self.active.get('telescope')
        protractor = self.active.get('protractor')
        if self.count('telescope_essence') or self.count('protractor_essence') and index in (0,4,15,19):return tuple(j for j in range(20) if j!=index)
        if (telescope and telescope.saved_value+1 >= DATA['telescope']['values'][0]) or (
            protractor and protractor.saved_value+1 >= DATA['protractor']['values'][0] and index in (0,4,15,19)):
            return tuple(j for j in range(20) if j!=index)
        if self.count('protractor_essence') or protractor and protractor.saved_value+1>=DATA['protractor']['values'][0]:
            return tuple(dict.fromkeys(near+(0,15,4,19)))
        return near

    def modify(self, cells, bonuses, multipliers):
        for t, item in self.active.items():
            v = DATA[t]['values']
            for n, s in enumerate(cells):
                if t in GROUP_ADD and GROUP_ADD[t] in GROUPS[s.type]:
                    bonuses[n] += v[2 if t=='chicken_coop' else 0]*item.count
                if t in TYPE_ADD and s.type==TYPE_ADD[t]:
                    bonuses[n] += v[0]*item.count
                if t in ('watering_can','watering_can_essence') and s.type=='seed':bonuses[n]+=v[1 if t=='watering_can' else 0]*item.count
                if t=='lucky_dice_essence' and s.type in ('d3','d5'):bonuses[n]+=v[1]*item.count
                if t=='ricky_the_banana' and s.type in ('banana','banana_peel'):bonuses[n]+=v[0]*item.count
                if t=='nori_the_rabbit' and s.type in ('rabbit','rabbit_fluff'):bonuses[n]+=v[0]*item.count
                if (t in TYPE_MULTI and s.type==TYPE_MULTI[t]) or (t in GROUP_MULTI and GROUP_MULTI[t] in GROUPS[s.type]):multipliers[n]*=v[0]**item.count
                if t=='triple_coins' and s.type=='coin':
                    multipliers[n] *= v[0]**item.count
                if t=='black_cat' and s.type=='cat':
                    multipliers[n] *= v[2]**item.count
                if t=='lemon_essence' and s.type=='empty':
                    bonuses[n] += v[1]*item.count

    def finish(self, cells, destroyed, payouts, neighbors, *, boards=None, destruction_count=None,destroyed_symbols=None,generated_count=0,pre_credits=None,history=None,inventory_counts=None):
        counts = Counter(s.type for s in cells if s.type!='empty')
        empty = sum(s.type=='empty' for s in cells)
        # Conditions may trigger before OR after the destruction/transform pass.
        final_counts = Counter(s.type for n,s in enumerate(cells) if n not in destroyed and s.type!='empty')
        final_empty = empty+len(destroyed)
        states=list(boards) if boards is not None else [cells,tuple(s for n,s in enumerate(cells) if n not in destroyed)]
        count_states=[Counter(s.type for s in state if s.type!='empty') for state in states]
        empty_states=[sum(s.type=='empty' for s in state) for state in states] if boards is not None else [empty,final_empty]
        destructions=len(destroyed) if destruction_count is None else destruction_count
        def trigger(t, v):
            base=t.removesuffix('_essence')
            if base=='red_pepper': return any(all(c==1 for c in cs.values()) for cs in count_states)
            if base=='green_pepper': return any(max(cs.values(),default=0)>=v[1] for cs in count_states)
            if base=='blue_pepper': return max(empty_states)>=v[1]
            if base=='yellow_pepper': return min(empty_states)==0
            if base=='cyan_pepper': return any(max(cs.values(),default=0)<v[1] for cs in count_states)
            if base=='purple_pepper':
                for state in states if boards is not None else [cells]:
                    visited=set()
                    for start,s in enumerate(state):
                        if start in visited or s.type=='empty': continue
                        stack=[start]; visited.add(start); size=0
                        while stack:
                            n=stack.pop(); size+=1
                            for j in neighbors[n]:
                                if j not in visited and state[j].type==s.type:
                                    stack.append(j); visited.add(j)
                        if size>=v[1]: return True
                return False
            raise ValueError(t)
        income = 0
        updated=[]
        deferred=[]
        for item in self.items:
            if item.disabled:
                updated.append(item); continue
            t=item.type; v=DATA[t]['values']; n=item.count
            value=0; saved=item.saved_value; consume=False
            if t in FIXED: value=v[0]*n
            elif t in ('egg_carton','fish_bowl'):value=saved*v[0]*n
            elif t=='coin_on_a_string':value=v[0]*n
            elif t in ('egg_carton_essence','fish_bowl_essence','coin_on_a_string_essence','lint_roller_essence','flush_essence','barrel_o_dwarves_essence'):consume=saved>=v[0]
            elif t in ('sunglasses','sunglasses_essence'):
                if self.context.get('resources',{}).get('removals',0)>=v[1]:
                    self.resources['removals']+=v[0]*n;consume=t.endswith('_essence')
            elif t in ('ancient_lizard_blade','ancient_lizard_blade_essence'):
                cs=inventory_counts or final_counts
                value=max(v[3],(v[0]-sum(c>=v[2] for c in cs.values())*v[1])*n);consume=t.endswith('_essence')
            elif t=='void_portal':
                value=saved//v[1]*n
                if destructions:
                    saved=len((history or {}).get('destroyed',[]))
                    if value<saved/v[1]:value=saved//v[1]*n
            elif t=='void_portal_essence':
                if destructions:value=len((history or {}).get('destroyed',[]))*n;consume=value>0
            elif t=='chili_powder':value=2*self.persistent['pepper_acquisitions']*n
            elif t in ('booster_pack_essence','treasure_map_essence'):
                saved+=1;consume=saved>=v[1 if t=='booster_pack_essence' else 0]
                if consume:
                    if t=='treasure_map_essence':self.after_spin_symbols.extend(['key','mega_chest'])
                    else:self.pending_choices.extend([('symbols',dict(forced_rarity=[r]*3)) for r in ['uncommon']*v[0]+['very_rare']*v[2]])
            elif t in ('frozen_pizza','treasure_map','blue_suits','red_suits'):saved+=1
            elif t in ('credit_card','oil_can'):saved=(saved+1)%v[0]
            elif t=='credit_card_essence':consume=True
            elif t in ('oil_can_essence','swapping_device_essence'):consume=saved>=v[0]
            elif t in ('void_party','mobius_strip'):saved=0
            elif t=='lucky_seven_essence':saved+=1;consume=saved>=v[0]
            elif t=='zaroffs_contract_essence':
                if t in self.consumed:value=v[0]*n
            elif t=='lefty_the_rabbit_essence':consume=any(sum(cs[k] for k in ('rabbit','rabbit_fluff'))>=v[0] for cs in count_states)
            elif t=='turtle_and_rabbit':
                consume=any(any(s.type=='rabbit' and pos%5==0 for pos,s in enumerate(state)) and any(s.type=='turtle' and pos%5==4 for pos,s in enumerate(state)) for state in states)
                if consume:value=v[0]*n
            elif t in ('checkered_flag_essence','lucky_dice_essence'):
                saved+=sum((s.type in ('d3','d5') and payouts[pos]!=0) if t=='lucky_dice_essence' else ('slow' in GROUPS[s.type] and payouts[pos]>0) for pos,s in enumerate(states[-1]))
                consume=saved>=v[0]
            elif t=='brown_pepper':value=self.generated_value
            elif t=='brown_pepper_essence':value=self.generated_essence_value
            elif t in ('lunchbox_essence','adoption_papers_essence'):
                if t in self.consumed:value=v[1]*n
            elif t=='mining_pick_essence':
                saved+=sum('minerlikes' in GROUPS[s.type] for s in (destroyed_symbols or []));consume=saved>=v[0]
                if consume:value=v[1]*n
            elif t=='mining_pick':value=v[0]*n*sum('minerlikes' in GROUPS[s.type] for s in (destroyed_symbols if destroyed_symbols is not None else [cells[i] for i in destroyed]))
            elif t=='lucky_seven':
                if n>=v[0]:value=v[1];item=replace(item,count=n-v[0])
            elif t.removesuffix('_essence') in FIXED:
                saved+=1; value=v[1]*n; consume=saved>=v[0]
            elif t in PEPPERS or t.removesuffix('_essence') in PEPPERS:
                if trigger(t,v): value=v[0]*n; consume=t.endswith('_essence')
            elif t=='black_pepper': value=destructions*v[0]*n
            elif t=='black_pepper_essence': value=destructions*v[0]*n; consume=bool(destructions)
            elif t=='lemon_essence': consume=max(empty_states)>=v[0]
            elif t in ('lucky_carrot_essence','golden_carrot_essence'):
                saved+=1
                if saved>=v[1]:
                    consume=True
                    self.forced_rarities.append(dict(forced_rarity=['very_rare']*v[0],or_better=True))
            elif t=='piggy_bank': value=-v[0]; saved+=v[0]
            elif t=='piggy_bank_essence':
                value=-v[0]; saved+=1
                if saved>=v[1]: value+=v[2]*n; consume=True
            elif t in ('telescope','protractor'):
                saved+=1
                if saved>=v[0]: saved-=v[0]
            elif t in ('dishwasher','cardboard_box','shattered_mirror'):
                saved+=1
                if saved>=v[1]:
                    saved=0
                    if t=='shattered_mirror': value=v[0]*n
                    else: self.resources['essences' if t=='dishwasher' else 'removals']+=v[0]*n
            elif t in ('telescope_essence','protractor_essence'):
                saved+=1;consume=saved>=v[0]
            elif t in ('recycling_essence','dishwasher_essence','cardboard_box_essence'):
                saved+=int(t!='recycling_essence');consume=saved>=v[0]
                if consume:self.resources[{'recycling_essence':'rerolls','dishwasher_essence':'essences','cardboard_box_essence':'removals'}[t]]+=v[1]*n
            elif t=='recycling': self.resources['rerolls']+=v[0]*n
            elif t in ('black_cat','white_pepper','white_pepper_essence','swear_jar','swear_jar_essence','devils_deal_essence'):
                deferred.append((len(updated),item)); updated.append(item); continue
            if self.fine_print.has(17,t):value-=n
            income+=value+(pre_credits or {}).get(t,0)
            if consume: self.consumed.add(t)
            updated.append(replace(item,saved_value=saved))
        subtotal=sum(payouts)+income
        for index,item in deferred:
            t=item.type; v=DATA[t]['values']; n=item.count
            value=0; saved=item.saved_value
            if t=='devils_deal_essence':
                charges=item.destroy_counters;uses=0
                while (charges-uses>0 or charges==0 and uses==0) and self.context.get('spins_left',2)==1 and self.context.get('coins',999)+subtotal+value<self.context.get('rent',25):
                    value+=v[0];uses+=1
                if uses:
                    self.consumed.add(t)
                    self.persistent['destroyed_types'].extend([t]*(uses-1))
                    item=replace(item,destroy_counters=charges-(uses-1))
            elif t=='black_cat' and subtotal%v[1]==0: value=v[0]*n
            elif t.startswith('white_pepper') and subtotal%v[1]==0:
                value=v[0]*n
                if t.endswith('_essence'): self.consumed.add(t)
            elif t=='swear_jar' and subtotal<v[2]: value=-v[0]; saved+=v[0]
            elif t=='swear_jar_essence' and subtotal<=v[0]: value=v[1]*n; self.consumed.add(t)
            # The original end-of-spin predicate clears the entire item value
            # when inactive, including its fine-print penalty. Negative base
            # diffs (swear jar) are not multiplied by item_count.
            if value and self.fine_print.has(17,t):value-=n
            income+=value
            updated[index]=replace(item,saved_value=saved)
        late_resources={k:0 for k in self.resources}
        def after_destroy_start(items,t):
            nonlocal income
            if t=='treasure_map_essence':
                from pure_actions import symbol_added
                for child in ('key','mega_chest'):
                    items,extra,rs=symbol_added(items,self.persistent,[child]);income+=extra
                    # These callbacks both credit token inventory directly and
                    # queue Extra Sum, which finalize_clumps credits again.
                    for k,n in rs.items():
                        self.resources[k]+=2*n
                        late_resources[k]+=n
            return items
        remaining=consume_items(updated,self.consumed,self.persistent,after_destroy_start)
        if not (self.context.get('boss_hp') is not None and sum(payouts)+income>=self.context['boss_hp']) and self.context.get('spins_left',2)==1 and any(i.type=='coffee_essence' and not i.disabled for i in remaining):
            remaining=consume_items(remaining,{'coffee_essence'},self.persistent)
            self.extra_spins=DATA['coffee_essence']['values'][0]
            # Coffee finalizes a second time. Late additions have already put
            # these token rewards in Extra Sum, so that queued part is credited
            # once more (the direct inventory credit is not repeated).
            for k,n in late_resources.items():self.resources[k]+=n
        return income,tuple(remaining),self.resources


def consume_items(updated,consumed,persistent,on_destroy=None):
    """Consume registered items in acquisition order, including Popsicle charges."""
    persistent.setdefault('destroyed_items',[])
    persistent.setdefault('destroyed_types',list(persistent['destroyed_items']))
    remaining={i.type:i for i in updated if i.count>0}
    destroyed_this_spin=set()
    def destroy(t):
        if t in destroyed_this_spin:return
        item=remaining.get(t)
        if item is None:return
        if on_destroy:
            changed=on_destroy(list(remaining.values()),t)
            remaining.clear();remaining.update((i.type,i) for i in changed)
            item=remaining.get(t)
            if item is None:return
        if t!='lucky_seven':persistent['destroyed_types'].append(t)
        if item.count>1:remaining[t]=replace(item,count=item.count-1,saved_value=0)
        elif item.destroy_counters>1:
            remaining[t]=replace(item,destroy_counters=item.destroy_counters-1,saved_value=0)
            destroyed_this_spin.add(t)
        else:
            del remaining[t]
            persistent['destroyed_items'].append(t)
            if t.endswith('_essence') and t!='popsicle_essence':destroy('popsicle_essence')
    for item in updated:
        if item.type in consumed:destroy(item.type)
    remaining=list(remaining.values())
    return remaining


def coverage():
    from pure_draft import EXCLUDED_ITEMS
    return {t:dict(kind=data['kind'],scope='excluded' if t in EXCLUDED_ITEMS else 'included',
                   settlement='implemented_unverified' if t in SUPPORTED else 'excluded',
                   full_lifecycle='excluded' if t in EXCLUDED_ITEMS else 'implemented',
                   source_refs=data['source_refs']) for t,data in DATA.items()}


def acquire_item(items,t,context=None):
    """Original acquisition-time essence charge initialization; loading is separate."""
    result=list(items)
    if 'pepper' in DATA[t]['groups'] and context and 'persistent' in context:
        p=context['persistent'];p['pepper_acquisitions']=p.get('pepper_acquisitions',sum(i.count for i in items if 'pepper' in DATA[i.type]['groups']))+1
    previous=next((i for i in result if i.type==t),None)
    if previous:
        result[result.index(previous)]=replace(previous,count=previous.count+1)
        return result
    owned={i.type:i for i in result if not i.disabled}
    from pure_draft import EXCLUDED_ITEMS
    new=Item(t,disabled=t in EXCLUDED_ITEMS and t not in SUPPORTED,saved_value=len((context or {}).get('history',{}).get('destroyed',[])) if t=='void_portal' else 0)
    if t.endswith('_essence') and t!='popsicle_essence':
        if 'popsicle' in owned:new=replace(new,destroy_counters=owned['popsicle'].count+1)
        elif 'popsicle_essence' in owned:new=replace(new,destroy_counters=2)
    elif t=='popsicle':
        if 'popsicle_essence' in owned:
            result=[replace(i,destroy_counters=2) if i.type=='popsicle_essence' and i.destroy_counters==0 else i for i in result]
        else:result=[replace(i,destroy_counters=2) if i.type.endswith('_essence') and i.destroy_counters==0 else i for i in result]
    elif t=='popsicle_essence':
        new=replace(new,destroy_counters=owned['popsicle'].count+1 if 'popsicle' in owned else 0)
        result=[replace(i,destroy_counters=2) if i.type.endswith('_essence') and 0<=i.destroy_counters<2 else i for i in result]
    result.append(new)
    return result

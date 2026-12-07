"""Deterministic symbol families, with original catalog groups and parameters."""
from dataclasses import replace
from pure_items import CATALOG, GROUPS

NAMES='mrs_fruit archaeologist pirate rabbit candy beer wine dwarf toddler coconut_half monkey sapphire dog golden_egg bear honey goldfish crab present dud wolf chef beastmaster witch farmer comedian general_zaroff'.split()
BASE_EXT={t:int(CATALOG['symbols'][t]['value']) for t in NAMES}
VALUES={t:CATALOG['symbols'][t]['values'] for t in NAMES}
CONSUMERS={
    'mrs_fruit':('fruitlikes','permanent'),
    'archaeologist':('archlikes','permanent'),
    'pirate':('piratelikes','permanent'),
    'dwarf':('dwarflikes','value'),
    'monkey':('monkeylikes','value'),
    'toddler':('toddlerlikes','fixed'),
    'bear':('honey','fixed_type'),
    'goldfish':('bubble','fixed_type'),
    'general_zaroff':('human','fixed'),
}
BUFF_GROUPS={'chef':'food','beastmaster':'animal','witch':'witchlikes','farmer':'farmerlikes','comedian':'funny'}


def advance_growth(cells, emit):
    for i,s in enumerate(cells):
        if s.type in ('rabbit','wine') and s.times_displayed==VALUES[s.type][1]:
            amount=VALUES[s.type][0]
            cells[i]=replace(s,permanent_bonus=s.permanent_bonus+amount)
            emit('growth','permanent_bonus',i,i,amount)


def local_effects(cells, bonuses, multipliers, destroyed, item_rules, neighbors):
    for i,s in enumerate(cells):
        adjacent=item_rules.adjacent(i,neighbors)
        if s.type in BUFF_GROUPS:
            for j in adjacent:
                if BUFF_GROUPS[s.type] in GROUPS[cells[j].type]:multipliers[j]*=VALUES[s.type][0]
        if s.type=='dog' and any('doglikes' in GROUPS[cells[j].type] for j in adjacent):
            bonuses[i]+=VALUES['dog'][0]
        if s.type=='crab':
            bonuses[i]+=VALUES['crab'][0]*sum(cells[j].type=='crab' for j in range(i//5*5,i//5*5+5) if j!=i)
        if s.type=='rabbit':
            multipliers[i]*=3**item_rules.count('lucky_carrot')*5**item_rules.count('golden_carrot')
        if s.type=='present' and s.times_displayed>=VALUES['present'][0]-5*item_rules.count('time_machine'):
            destroyed.add(i)
        if s.type=='dud' and s.times_displayed>=VALUES['dud'][0]:destroyed.add(i)


def consume(cells, bonuses, multipliers, destroyed, item_rules, neighbors, order, emit):
    dynamic=[];rewards=[];late_bonuses=[0]*len(cells)
    for i in order:
        t=cells[i].type
        if t not in CONSUMERS:continue
        group,mode=CONSUMERS[t];amount=VALUES[t][0]
        for j in item_rules.adjacent(i,neighbors):
            target=cells[j]
            if not (target.type==group if mode=='fixed_type' else group in GROUPS[target.type]):continue
            destroyed.add(j)
            emit('destroy','mark',i,j,target.type)
            rewards.append((i,j,mode,amount))
    # All marked symbols become empty before destruction rewards are delivered.
    # Permanent growth resolves the giver's previous form; value bonuses target
    # the current cell instead. Keep those accounts separate.
    recipient_forms={}
    registration={}
    # Destruction clears incoming callbacks. Each destroyed cell then registers
    # itself and its row-major neighbors; registration is shared across cells.
    # This is add_c_effs(true), in the column-major destruction queue order.
    for dead in order:
        if dead not in destroyed:continue
        for giver in (dead,*item_rules.adjacent(dead,neighbors)):
            registration.setdefault(giver,len(registration))
    for i,j,mode,amount in sorted(rewards,key=lambda r:registration[r[0]]):
        signature=(j,cells[i].type,mode)
        form='empty' if i in destroyed else cells[i].type
        # Original extra_targets broadcasts to matching CURRENT giver types
        # before the previous-form effect hash suppresses later callbacks.
        # Dead and surviving consumers therefore form separate groups; the
        # first re-registered giver determines the receiving group.
        if recipient_forms.setdefault(signature,form)!=form:continue
        if mode=='permanent':
            cells[i]=replace(cells[i],permanent_bonus=cells[i].permanent_bonus+amount)
            emit('growth','permanent_bonus',i,i,amount)
        elif mode=='value':dynamic.append((i,j,amount))
        elif i in destroyed:
            late_bonuses[i]+=amount
            emit('post_destroy','current_cell_bonus',j,i,amount)
        else:bonuses[i]+=amount
    # Destroy bonuses are part of the food's value before dynamic rewards.
    for j in destroyed:
        if cells[j].type=='present':bonuses[j]+=VALUES['present'][1]
    for i,j,factor in dynamic:
        target=cells[j]
        value=BASE_EXT.get(target.type)
        if value is None:raise ValueError('Dynamic consumer food requires an explicit base value')
        value+=target.permanent_bonus+bonuses[j]
        payout=value if value<0 else value*target.permanent_multiplier*multipliers[j]
        if i in destroyed:late_bonuses[i]+=factor*payout
        else:bonuses[i]+=factor*payout
        emit('bonus','food_value',j,i,factor*payout)
    return late_bonuses

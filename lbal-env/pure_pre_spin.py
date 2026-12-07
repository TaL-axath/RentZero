"""Inventory-wide automatic removal before reel shuffling (Reel.gd)."""
from dataclasses import replace
from pure_items import Item,DATA

REMOVERS={'egg_carton':{'egg'},'coin_on_a_string':{'coin'},'flush':{'clubs','spades','hearts','diamonds'},'lint_roller':{'rabbit_fluff'},'fish_bowl':{'goldfish'},'barrel_o_dwarves_essence':{'dwarf'}}
REMOVERS.update({t+'_essence':types for t,types in list(REMOVERS.items()) if not t.endswith('_essence')})

def pre_spin(inventory,items,fine_print=None):
    inventory=list(inventory);items=[Item.parse(i) for i in items];removed=[];credits={}
    for item in items:
        if item.disabled or item.type not in REMOVERS:continue
        targets={t for t in REMOVERS[item.type] if fine_print is None or fine_print.removable(t)}
        removed.extend(s.type for s in inventory if s.type in targets)
        inventory=[s for s in inventory if s.type not in targets]
    for index,item in enumerate(items):
        t=item.type
        if item.disabled or t not in REMOVERS:continue
        number=sum(s in REMOVERS[t] for s in removed);v=DATA[t]['values'];saved=item.saved_value
        if t=='egg_carton':saved=min(v[1],saved+number*v[0])
        elif t=='fish_bowl':saved+=number*v[0]
        elif t.endswith('_essence'):
            saved+=number;credits[t]=number*v[1]*(1 if t in ('lint_roller_essence','flush_essence') else item.count)
        else:credits[t]=number*v[1 if t=='coin_on_a_string' else 0]*item.count
        items[index]=replace(item,saved_value=saved)
    return inventory,items,credits,removed

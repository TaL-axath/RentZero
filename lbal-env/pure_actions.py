"""Passive triggers attached to legal player decisions, without any presentation."""
from pure_items import DATA,consume_items

SPEND_ITEMS={'spend_removal_token':'gray_pepper','spend_reroll_token':'lime_pepper','skip':'pink_pepper'}

def spend_trigger(items,persistent,event):
    t=SPEND_ITEMS[event];owned={i.type:i for i in items if not i.disabled}
    normal=owned.get(t);essence=owned.get(t+'_essence')
    income=DATA[t]['values'][0]*normal.count if normal else 0
    if essence:
        income+=DATA[essence.type]['values'][0]*(max(1,essence.count-1) if t=='gray_pepper' else 1)
        items=consume_items(items,{essence.type},persistent)
    return items,income


def symbol_added(items,persistent,types):
    """Main.add_tile callbacks outside a spin; one call may add several symbols."""
    from dataclasses import replace
    from pure_items import GROUPS,acquire_item
    income=0;resources=dict(rerolls=0,removals=0,essences=0)
    def find(t):return next((i for i in items if i.type==t and not i.disabled),None)
    normal=find('brown_pepper')
    if normal:income+=DATA[normal.type]['values'][0]*normal.count
    essence=find('brown_pepper_essence')
    if essence:
        income+=DATA[essence.type]['values'][0]*len(types)
        items=consume_items(items,{essence.type},persistent)
    for t in ('frozen_pizza_essence','shattered_mirror_essence','symbol_bomb_small_essence','symbol_bomb_big_essence','symbol_bomb_very_big_essence','symbol_bomb_quantum_essence'):
        item=find(t)
        if item:
            item2=replace(item,saved_value=item.saved_value+1);items[items.index(item)]=item2
            v=DATA[t]['values']
            if item2.saved_value>=v[0]:
                items=consume_items(items,{t},persistent)
                if t=='shattered_mirror_essence':income+=v[2]
                elif t=='symbol_bomb_quantum_essence':items=acquire_item(items,'symbol_bomb_quantum')
                elif t.startswith('symbol_bomb_'):resources['removals']+=v[1]
    for symbol in types:
        for t,g in (('lunchbox_essence','food'),('adoption_papers_essence','animal')):
            item=find(t)
            if item and g in GROUPS[symbol]:
                item2=replace(item,saved_value=item.saved_value+1);items[items.index(item)]=item2
                if item2.saved_value>=DATA[t]['values'][0]:
                    items=consume_items(items,{t},persistent);income+=DATA[t]['values'][1]
    return items,income,resources

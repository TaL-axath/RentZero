"""Group generation uses rarity selection before uniform member selection."""
from pure_items import CATALOG
from pure_draft import RARITIES, SYMBOL_CHANCES


def choose_group(group,rng,*,minimum=None,rent_paid=0,multiplier=1,roll=None,choice=None,rarity_overrides=None):
    pools={r:sorted(t for t,row in CATALOG['symbols'].items()
                    if group in row['groups'] and (rarity_overrides or {}).get(t,row['rarity'])==r) for r in RARITIES}
    uncommon,rare,very_rare=[p*multiplier for p in SYMBOL_CHANCES[min(rent_paid,6)]]
    roll=rng.random() if roll is None else roll
    rarity=minimum or 'common'
    if roll<very_rare and pools['very_rare']:rarity='very_rare'
    elif roll<very_rare+rare and rarity!='very_rare' and pools['rare']:rarity='rare'
    elif roll<very_rare+rare+uncommon and rarity not in ('rare','very_rare') and pools['uncommon']:rarity='uncommon'
    for r in [rarity]+([] if minimum else [r for r in RARITIES if r!=rarity]):
        if pools[r]:return rng.choice(pools[r]) if choice is None else pools[r][choice%len(pools[r])]
    return None

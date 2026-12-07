"""Original three-card rarity thresholds and forced-rarity queue, no UI.

Full content pools are retained. Implementation availability is an action mask,
never an invisible redraw or change to the rarity probabilities.
"""
from copy import deepcopy
from pure_items import CATALOG, DATA

RARITIES=('common','uncommon','rare','very_rare')
SYMBOL_CHANCES=((0,0,0),(.1,0,0),(.2,.01,0),(.25,.01,0),(.29,.015,.005),(.3,.015,.005),(.3,.015,.005))
ITEM_CHANCES=((0,0,0),(0,0,0),(.1,0,0),(.2,.025,0),(.25,.025,0),(.3,.0375,.0125),(.375,.05,.015))
EXCLUDED_ITEMS={'credit_card','credit_card_essence','copycat','copycat_essence',
                'oil_can','oil_can_essence','swapping_device','swapping_device_essence',
                'symbol_bomb_small','symbol_bomb_big','symbol_bomb_very_big','symbol_bomb_quantum',
                'booster_pack','piggy_bank','swear_jar','barrel_o_dwarves','lunchbox','treasure_map',
                'comfy_pillow','comfy_pillow_essence','adoption_papers','goldilocks','blue_suits','red_suits','coffee','devils_deal'}


class ForcedQueue:
    def __init__(self): self.groups=[]

    def extend(self, groups):
        for group in groups:
            if any(r not in RARITIES for r in group['forced_rarity']): raise ValueError('Invalid rarity')
            if group['forced_rarity']: self.groups.append(deepcopy(group))

    def take(self, count=3):
        mode=self.groups[0].get('or_better',True) if self.groups else True
        result=[]
        while len(result)<count and self.groups:
            result.append(self.groups[0]['forced_rarity'].pop(0))
            if not self.groups[0]['forced_rarity']: self.groups.pop(0)
        # Original queue uses the FIRST group's mode for the entire offer,
        # even when this draw crosses groups with different modes.
        return dict(forced_rarity=result,or_better=mode)


def rent_guarantees(paid):
    if paid==0:return []
    if paid<=5:return ['uncommon']*3
    if paid<=8:return ['rare','uncommon','uncommon']
    if paid==9:return ['rare','rare','uncommon']
    return ['rare']*3


def draw_offer(rng, *, kind='symbols', rent_paid=0, multiplier=1.0, forced=None,
               owned=(), recently_destroyed=(), unlocked=False, rarity_overrides=None,
               rolls=None, preserve_forced_order=False, count=3):
    if kind not in ('symbols','items'):raise ValueError('Unknown offer kind')
    if type(rent_paid) is not int or rent_paid<0:raise ValueError('Rent count must be nonnegative')
    if multiplier<0:raise ValueError('Negative rarity multiplier')
    if type(count) is not int or not 0<=count<=3:raise ValueError('Only 0..3 candidates supported')
    data=CATALOG['symbols'] if kind=='symbols' else DATA
    pools={r:[] for r in (*RARITIES,'essence')}
    overrides=rarity_overrides or {}
    excluded=set()
    if kind=='items':excluded.update(owned);excluded.update(recently_destroyed)
    elif 'highlander' in owned:excluded.add('highlander')
    if not unlocked:excluded.update(['essence_capsule'] if kind=='symbols' else ['dishwasher','popsicle'])
    for t,row in data.items():
        rarity=overrides.get(t,row['rarity'])
        if rarity in pools and t not in excluded:pools[rarity].append(t)
    chances=(SYMBOL_CHANCES if kind=='symbols' else ITEM_CHANCES)[min(rent_paid,6)]
    uncommon,rare,very_rare=[p*multiplier for p in chances]
    constraint=deepcopy(forced or {})
    fixed=list(constraint.get('forced_rarity',[]))
    if any(r not in (*RARITIES,'essence') for r in fixed):raise ValueError('Invalid forced rarity')
    if not preserve_forced_order:rng.shuffle(fixed)
    if rolls is not None and (len(rolls)!=count or any(not 0<=x<1 for x in rolls)):raise ValueError('Invalid rarity rolls')
    result=[]
    for index in range(count):
        roll=rolls[index] if rolls is not None else rng.random()
        if index<len(fixed) and not constraint.get('or_better',False):
            rarity=fixed[index]
            if kind=='symbols':
                while rarity in RARITIES[1:] and not pools[rarity]:rarity=RARITIES[RARITIES.index(rarity)-1]
        else:
            if roll<very_rare and pools['very_rare']:rarity='very_rare'
            elif roll<very_rare+rare and pools['rare']:rarity='rare'
            elif roll<very_rare+rare+uncommon and pools['uncommon']:rarity='uncommon'
            else:rarity='common'
            if index<len(fixed) and constraint.get('or_better',False):
                if RARITIES.index(fixed[index])>RARITIES.index(rarity):rarity=fixed[index]
        if pools[rarity]:
            symbol=rng.choice(pools[rarity]);pools[rarity].remove(symbol)
        elif kind=='symbols':symbol='coin'
        elif rarity=='essence':symbol='pool_ball_essence'
        else:
            # Normal items can repeat OWNED items after exhausting this rarity,
            # but never duplicate another current candidate in that fallback.
            fallback=[t for t,row in data.items() if row['rarity']==rarity and t not in result]
            if not fallback:raise ValueError('Empty original fallback pool')
            symbol=rng.choice(fallback)
        result.append(symbol)
    return result


def symbol_rarity_overrides(items,persistent):
    owned={i.type for i in items if not i.disabled}
    overrides={}
    if 'lucky_seven_essence' in persistent.get('destroyed_items',[]):overrides['chemical_seven']='common'
    if 'void_party' in owned:overrides.update({t:'common' for t in ('void_creature','void_fruit','void_stone')})
    if 'rain_cloud' in owned:overrides['rain']='common'
    if 'dark_humor' in owned:overrides['comedian']='uncommon'
    if 'flush' in owned:overrides.update({t:'common' for t in ('clubs','spades','diamonds','hearts')})
    return overrides

"""Run-wide bonuses also apply to future symbols and transformed forms."""
from dataclasses import replace
from pure_items import GROUPS


def apply_bonuses(symbol,bonuses):
    for b in bonuses:
        if b.get('type')==symbol.type or b.get('groups') in GROUPS[symbol.type]:
            symbol=replace(symbol,permanent_bonus=symbol.permanent_bonus+b.get('bonus',0),
                           permanent_multiplier=symbol.permanent_multiplier*b.get('multiplier',1))
    return symbol


PERMANENT_ESSENCES={
    'copycat_essence':('type',('cat',),'multiplier'),
    'cleaning_rag_essence':('groups',('gem',),'multiplier'),
    'fruit_basket_essence':('groups',('fruit',),'multiplier'),
    'goldilocks_essence':('type',('bear',),'bonus'),
    'undertaker_essence':('type',('spirit',),'bonus'),
    'triple_coins_essence':('type',('coin',),'bonus'),
    'nori_the_rabbit_essence':('type',('rabbit','rabbit_fluff'),'multiplier'),
}

PERMANENT_ESSENCES.update({
    'black_cat_essence':('type',('cat',),'multiplier'),
    'ritual_candle_essence':('groups',('fossillikes',),'multiplier'),
    'holy_water_essence':('groups',('hex',),'multiplier'),
    'blue_suits_essence':('type',('clubs','spades'),'bonus'),
    'red_suits_essence':('type',('hearts','diamonds'),'bonus'),
    'anthropology_degree_essence':('groups',('human',),'multiplier'),
})

PERMANENT_ESSENCES.update({
    'cursed_katana_essence':('type',('ninja',),'bonus'),
    'ricky_the_banana_essence':('type',('banana','banana_peel'),'bonus'),
    'kyle_the_kernite_essence':('groups',('kyle',),'bonus'),
    'birdhouse_essence':('groups',('bird',),'bonus'),
})

EVENT_ESSENCES={
    'pizza_the_cat_essence':('type',('cat',),'multiplier'),
    'maxwell_the_bear_essence':('type',('bear',),'multiplier'),
    'oswald_the_monkey_essence':('type',('monkey',),'multiplier'),
    'dwarven_anvil_essence':('type',('dwarf',),'multiplier'),
    'jackolantern_essence':('groups',('halloween',),'multiplier'),
    'rain_cloud_essence':('type',('flower','rain'),'bonus'),
    'chicken_coop_essence':('groups',('chickenstuff',),'bonus'),
}

EVENT_ESSENCES['dark_humor_essence']=('groups',('funny',),'bonus')
DESTRUCTION_ESSENCES={'happy_hour_essence':'booze','void_party_essence':'void','mobius_strip_essence':'box'}
EVENT_ESSENCES.update({t:('groups',(g,),'multiplier') for t,g in DESTRUCTION_ESSENCES.items()})

PERMANENT_ESSENCES['fifth_ace_essence']=('groups',('suit',),'bonus')

PERMANENT_ESSENCES['quigley_the_wolf_essence']=('type',('wolf',),'bonus')

EVENT_ESSENCES['turtle_and_rabbit_essence']=('type',('rabbit','turtle'),'bonus')

EVENT_ESSENCES['ninja_and_mouse_essence']=('type',('ninja','mouse'),'bonus')
EVENT_ESSENCES['wanted_poster_essence']=('type',('bounty_hunter',),'multiplier')

EVENT_ESSENCES['clear_sky_essence']=('type',('sun','moon'),'multiplier')

EVENT_ESSENCES['frying_pan_essence']=('type',('omelette',),'multiplier')

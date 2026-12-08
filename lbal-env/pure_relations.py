"""Versioned structural relations, not a stochastic spin value oracle.

Every supported item has an explicit target family or a global/event role.
Edges describe potential interactions; topology, probability and callback order
remain in the simulator. No sampling, hidden state or future observation access.
"""
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pure_items import CATALOG, GROUPS, SUPPORTED, GROUP_ADD, TYPE_ADD, GROUP_MULTI, TYPE_MULTI
from pure_symbol_rules import CONSUMERS, BUFF_GROUPS
from pure_generation import RANDOM_SPAWN, CHESTS, SUITS, VOIDS, DESTROY_FOLLOWUP
from pure_persistent import PERMANENT_ESSENCES, EVENT_ESSENCES
from pure_pre_spin import REMOVERS

def names(s):return frozenset(s.split())
def group(g):return frozenset(t for t,gs in GROUPS.items() if g in gs)
ALL=frozenset(GROUPS)-{'empty'}
ARROWS=names('bronze_arrow silver_arrow golden_arrow')
CAPS=group('capsule')|names('reroll_capsule removal_capsule essence_capsule lucky_capsule rarity_capsule tedium_capsule buffing_powder item_capsule time_capsule hustler')
CONSUME={k:(names(g) if mode=='fixed_type' else group(g)) for k,(g,mode) in CONSUMERS.items()}
CONSUME.update(cat=names('milk'),mouse=names('cheese'),hooligan=group('spiritbox'),robin_hood=group('robinhates'),dame=names('martini'),bounty_hunter=names('thief'),diver=group('poslikes'),miner=group('minerlikes'),eldritch_beast=group('fossillikes'),key=frozenset(CHESTS),magic_key=frozenset(CHESTS),banana_peel=names('thief'))
BUFF={k:group(g) for k,g in BUFF_GROUPS.items()}
BUFF.update(bee=group('beelikes'),rain=names('flower'),sun=names('flower'),king_midas=names('coin'),billionaire=group('richlikes'),moon=group('night'),robin_hood=group('robinlikes'),dame=group('gem'),light_bulb=group('gem'),joker=frozenset(SUITS),card_shark=frozenset(SUITS),buffing_powder=ALL)
BUFF.update({t:ALL for t in ARROWS})
BUFF.update({t:names('clubs spades') if t in ('clubs','spades') else names('hearts diamonds') for t in SUITS})
# Targets that enable a source's own value, rather than receiving its buff.
SUPPORT={'dog':group('doglikes'),'omelette':group('omelettestuff'),'bee':group('beelikes'),
         'wildcard':ALL,'crab':names('crab'),'ninja':names('ninja')}
SUPPORT.update({t:names(t) for t in names('diamond watermelon cultist ruby emerald strawberry highlander')})
GROW={k:v for k,v in CONSUME.items() if k in names('mrs_fruit archaeologist pirate diver eldritch_beast')}
GROW.update(rain=names('seed'),sun=names('seed'),farmer=names('seed'))
SPAWN={k:frozenset(v) for k,v in RANDOM_SPAWN.items()}
SPAWN.update(banana=names('banana_peel'),coconut=names('coconut_half'),peach=names('seed'),pinata=names('candy'),golem=names('ore'),frozen_fossil=names('eldritch_beast'),moon=names('cheese'),urn=names('spirit'),big_urn=names('spirit'),tomb=names('spirit'),bar_of_soap=names('bubble'),king_midas=names('coin'),hex_of_midas=names('coin'),mine=names('ore'),ore=group('gem'),big_ore=group('gem'),bartender=group('booze'),seed=group('plant'),egg=names('chick'),chick=names('chicken'),coal=names('diamond'))
SPAWN.update({f'matryoshka_doll_{i}':names(f'matryoshka_doll_{i+1}') for i in range(1,5)})
HARM={'hex_of_draining':ALL,'hex_of_destruction':ALL,'midas_bomb':ALL,'d3':names('gambler'),'d5':names('gambler')}
HARM.update({t:names('target') for t in ARROWS})
SELF_DESTRUCT=frozenset(DESTROY_FOLLOWUP)|CAPS|names('bubble spirit light_bulb bar_of_soap mine chemical_seven midas_bomb dud')
PROTECT={'dove':SELF_DESTRUCT|frozenset().union(*CONSUME.values())}

# Item mappings reuse simulator tables, with explicit special families below.
ITEM_TARGETS={k:group(g) for k,g in {**GROUP_ADD,**GROUP_MULTI}.items()}
ITEM_TARGETS.update({k:names(t) for k,t in {**TYPE_ADD,**TYPE_MULTI}.items()})
ITEM_TARGETS.update({k:frozenset(v) for k,v in REMOVERS.items()})
for k,(mode,ts,_) in {**PERMANENT_ESSENCES,**EVENT_ESSENCES}.items():
    ITEM_TARGETS[k]=frozenset(ts) if mode=='type' else frozenset().union(*(group(g) for g in ts))
def family(keys,targets):
    for k in keys.split():ITEM_TARGETS[k]=frozenset(targets)
family('quiver quiver_essence',ARROWS)
family('capsule_machine capsule_machine_essence',CAPS)
family('lucky_carrot golden_carrot shedding_season shedding_season_essence',names('rabbit'))
family('nori_the_rabbit lefty_the_rabbit lefty_the_rabbit_essence',names('rabbit rabbit_fluff'))
family('turtle_and_rabbit turtle_and_rabbit_essence',names('rabbit turtle'))
family('ninja_and_mouse ninja_and_mouse_essence',names('ninja mouse'))
family('black_cat lucky_cat lucky_cat_essence copycat',names('cat'))
family('lunchbox',group('food'))
family('adoption_papers',group('animal'))
family('barrel_o_dwarves',names('dwarf'))
family('goldilocks',names('bear'))
family('blue_suits',names('clubs spades'))
family('red_suits',names('diamonds hearts'))
family('treasure_map',names('key treasure_chest'))
family('oil_can oil_can_essence swapping_device swapping_device_essence',ALL)
family('triple_coins',names('coin'))
family('cursed_katana',names('ninja'))
family('ricky_the_banana',names('banana banana_peel'))
family('quigley_the_wolf quigley_the_wolf_essence',names('dog wolf'))
family('dwarven_anvil dwarven_anvil_essence',names('dwarf')|group('minerlikes')|group('dwarflikes'))
family('wanted_poster wanted_poster_essence',names('thief bounty_hunter'))
family('zaroffs_contract zaroffs_contract_essence',group('human')|names('bounty_hunter'))
family('dark_humor dark_humor_essence',group('darkhumor')|group('funny')|names('comedian'))
family('clear_sky clear_sky_essence',names('sun moon')|BUFF['sun']|BUFF['moon'])
family('reroll reroll_essence lucky_dice lucky_dice_essence',names('d3 d5 gambler'))
family('fifth_ace fifth_ace_essence flush flush_essence',SUITS)
family('checkered_flag checkered_flag_essence',group('slow'))
family('time_machine time_machine_essence',names('coal golem frozen_fossil present matryoshka_doll_1 matryoshka_doll_2 matryoshka_doll_3 matryoshka_doll_4'))
family('watering_can watering_can_essence fertilizer fertilizer_essence',names('seed'))
family('x_ray_machine x_ray_machine_essence',names('ore big_ore'))
family('mining_pick mining_pick_essence',group('minerlikes'))
family('lockpick lockpick_essence',group('chest'))
family('grave_robber grave_robber_essence',group('spiritbox'))
family('looting_glove looting_glove_essence mobius_strip mobius_strip_essence',group('box'))
family('void_party void_party_essence',group('void'))
family('shrine',group('organism'))
family('shrine_essence undertaker undertaker_essence',names('spirit'))
family('frying_pan frying_pan_essence',group('omelettestuff')|names('egg omelette'))
family('guillotine guillotine_essence',names('billionaire'))
family('holy_water holy_water_essence',group('hex'))
family('conveyor_belt conveyor_belt_essence',group('spawner0')|group('spawner1')|names('rabbit'))
family('tax_evasion tax_evasion_essence',frozenset(t for t,r in CATALOG['symbols'].items() if float(r['value'])<0)|names('crow robin_hood hex_of_thievery'))
family('telescope telescope_essence protractor protractor_essence',frozenset(BUFF)|frozenset(CONSUME)|frozenset(SUPPORT)|names('dove seed amethyst pear'))
family('lunchbox_essence',group('food'))
family('adoption_papers_essence',group('animal'))
family('lemon lemon_essence',names('empty'))
family('rusty_gear rusty_gear_essence red_pepper red_pepper_essence green_pepper green_pepper_essence cyan_pepper cyan_pepper_essence purple_pepper purple_pepper_essence ancient_lizard_blade ancient_lizard_blade_essence',ALL)
family('black_pepper black_pepper_essence compost_heap compost_heap_essence void_portal void_portal_essence',SELF_DESTRUCT|frozenset().union(*CONSUME.values()))
# Global/event effects have no single pairwise symbol target.
GLOBAL_ITEMS=names('pool_ball horseshoe bowling_ball four_leaf_clover pool_ball_essence horseshoe_essence bowling_ball_essence four_leaf_clover_essence blue_pepper blue_pepper_essence yellow_pepper yellow_pepper_essence brown_pepper brown_pepper_essence gray_pepper gray_pepper_essence lime_pepper lime_pepper_essence pink_pepper pink_pepper_essence white_pepper white_pepper_essence piggy_bank piggy_bank_essence swear_jar swear_jar_essence lucky_seven lucky_seven_essence chili_powder chili_powder_essence sunglasses sunglasses_essence coffee_essence devils_deal_essence lucky_carrot_essence golden_carrot_essence recycling recycling_essence dishwasher dishwasher_essence cardboard_box cardboard_box_essence shattered_mirror shattered_mirror_essence frozen_pizza frozen_pizza_essence bag_of_holding bag_of_holding_essence booster_pack_essence treasure_map_essence symbol_bomb_small_essence symbol_bomb_big_essence symbol_bomb_very_big_essence symbol_bomb_quantum_essence symbol_bomb_quantum popsicle popsicle_essence')
# Source-only classification prevents silently forgetting a newly ported symbol.
SCALAR_SYMBOLS=names('empty anchor apple beer bubble candy cheese chemical_seven cherry coin crow d3 d5 dud essence_capsule flower gambler golden_egg honey hustler item_capsule jellyfish lucky_capsule magpie martini matryoshka_doll_5 milk orange owl pearl pufferfish rabbit rabbit_fluff rarity_capsule removal_capsule reroll_capsule sand_dollar sapphire shiny_pebble sloth snail spirit target tedium_capsule thief time_capsule turtle void_creature void_fruit void_stone wine hex_of_emptiness hex_of_hoarding hex_of_tedium hex_of_thievery present wolf')|frozenset(CHESTS)
SCALAR_SYMBOLS|=names('amethyst pear coconut_half')

FEATURES=tuple('consume_targets consumers buff_targets buff_sources growth_targets growth_sources support_targets support_sources spawn_consumers producer_sources harm_targets harm_sources protection_targets protectors item_partners same_type_others inventory_delta empty_delta overflow_delta dud_delta other_display_probability_delta intrinsic_payout removal_intrinsic_delta trigger_payout immediate_coins reroll_delta removal_delta essence_delta growth_remaining self_expiring no_effect cannot_destroy item_symbol_partners item_item_partners item_trigger_progress item_trigger_ready global_event_item luck_log_delta draft_modifier generated_partner_types is_remove is_pick is_reroll is_skip'.split())
GLOBAL_ITEMS |= names('booster_pack coffee comfy_pillow comfy_pillow_essence credit_card credit_card_essence devils_deal symbol_bomb_small symbol_bomb_big symbol_bomb_very_big')
VERSION=1
SCHEMA={'version':VERSION,'fields':FEATURES,'semantics':'structural_potential_v1','transform':'signed_log1p_except_probability_and_log_luck'}
FINGERPRINT=hashlib.sha256(json.dumps(SCHEMA,sort_keys=True).encode()).hexdigest()

def audit():
    from pure_logic import BASE
    symbol_sources=set(CONSUME)|set(BUFF)|set(GROW)|set(SUPPORT)|set(SPAWN)|set(HARM)|set(PROTECT)|set(SCALAR_SYMBOLS)
    missing_symbols=set(BASE)-symbol_sources
    missing_items=SUPPORTED-set(ITEM_TARGETS)-GLOBAL_ITEMS
    if missing_symbols or missing_items:raise ValueError(f'Unclassified relations: symbols={sorted(missing_symbols)}, items={sorted(missing_items)}')
    return {'version':VERSION,'fingerprint':FINGERPRINT,'dimensions':len(FEATURES),'symbols':{t:('structural' if t not in SCALAR_SYMBOLS else 'scalar_or_event') for t in sorted(BASE)},'items':{t:('targeted' if t in ITEM_TARGETS else 'global_or_event') for t in sorted(SUPPORTED)}}

@lru_cache(maxsize=128)
def tables(flags):
    flags=set(flags);consume=dict(CONSUME);buff=dict(BUFF);support=dict(SUPPORT);spawn=dict(SPAWN);grow=dict(GROW);harm=dict(HARM)
    if 'zaroffs_contract' in flags:consume['bounty_hunter']=group('human')
    if 'copycat' in flags:support['cat']=ALL
    if 'dwarven_anvil' in flags:consume['dwarf']=consume['dwarf']|group('minerlikes')
    if 'dark_humor' in flags:buff['comedian']=buff['comedian']|group('darkhumor')
    if 'fifth_ace' in flags:
        for t in SUITS:buff[t]=frozenset(SUITS)
    if flags & {'ninja_and_mouse','ninja_and_mouse_essence'}:support.update(ninja=names('ninja mouse'),mouse=names('ninja'))
    if 'turtle_and_rabbit_essence' in flags:support.update(rabbit=names('turtle'),turtle=names('rabbit'))
    if flags & {'shedding_season','shedding_season_essence'}:spawn['rabbit']=names('rabbit_fluff')
    if flags & {'frying_pan','frying_pan_essence'}:
        for t in group('omelettestuff'):consume[t]=consume.get(t,frozenset())|names('egg')
        spawn['egg']=spawn['egg']|names('omelette')
    # Buff receipt grows amethyst and pear; source grows seed via adjacency.
    for source,targets in buff.items():
        if targets & names('amethyst pear'):grow[source]=grow.get(source,frozenset())|(targets & names('amethyst pear'))
    outgoing=(consume,buff,grow,support,spawn,harm,PROTECT)
    incoming=tuple({t:frozenset(k for k,v in table.items() if t in v) for t in GROUPS} for table in outgoing)
    return outgoing,incoming

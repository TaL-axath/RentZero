"""Training action scope; passive payout items do not need on/off decisions.

This is a policy restriction, not a rewrite of native item rules. Essence timing,
board interactions, spawning/destruction, luck and inventory changes remain explicit.
"""
from pure_items import DATA, FIXED, PEPPERS, GROUP_ADD, TYPE_ADD, TYPE_MULTI, GROUP_MULTI

SCOPE_VERSION = 'economic-item-controls-v1'
EXTRA_OPERATION_ITEMS = frozenset(('oil_can','oil_can_essence','swapping_device','swapping_device_essence'))
# Explicitly no inventory/adjacency/rarity mutation, spending or limited duration.
PASSIVE_ECONOMY_ITEMS = frozenset(
    FIXED | PEPPERS | (set(GROUP_ADD)-{'holy_water'}) | set(TYPE_ADD) |
    set(TYPE_MULTI) | set(GROUP_MULTI) |
    {'black_cat','black_pepper','brown_pepper','gray_pepper','lime_pepper','pink_pepper',
     'white_pepper','ancient_lizard_blade','chili_powder','mining_pick','void_portal',
     'ninja_and_mouse','rusty_gear','nori_the_rabbit','looting_glove','dark_humor',
     'cardboard_box','dishwasher','recycling','sunglasses','reroll',
     # Their only destructive effect is explicit use; disabling adds no choice.
     'adoption_papers','barrel_o_dwarves','blue_suits','booster_pack','coffee',
     'comfy_pillow','devils_deal','goldilocks','lunchbox','red_suits','treasure_map',
     'symbol_bomb_small','symbol_bomb_big','symbol_bomb_very_big','symbol_bomb_quantum'}).difference(
        {'rain_cloud','dark_humor','quigley_the_wolf','dwarven_anvil','chicken_coop'})
NATIVE_NO_TOGGLE = frozenset(('popsicle','popsicle_essence','frozen_pizza_essence'))
OMIT_ENABLED_STATE = PASSIVE_ECONOMY_ITEMS | NATIVE_NO_TOGGLE
assert (OMIT_ENABLED_STATE | EXTRA_OPERATION_ITEMS) <= DATA.keys()

# User-approved simplification: do not learn delayed cash/buff activation solely
# to preserve duration, trigger timing or future Popsicle reuse. Keep the numeric
# encoding unchanged so old checkpoints retain exactly the same representation.
from pure_persistent import PERMANENT_ESSENCES, EVENT_ESSENCES
PURE_GAIN_ESSENCES = frozenset(
    (set(PERMANENT_ESSENCES)-{'quigley_the_wolf_essence','holy_water_essence'}) |
    (set(EVENT_ESSENCES)-{'clear_sky_essence','frying_pan_essence'}) |
    {t+'_essence' for t in FIXED | PEPPERS} |
    {'black_pepper_essence','brown_pepper_essence','gray_pepper_essence',
     'lime_pepper_essence','pink_pepper_essence','white_pepper_essence',
     'ancient_lizard_blade_essence','void_portal_essence','mining_pick_essence',
     'tax_evasion_essence','lefty_the_rabbit_essence','looting_glove_essence',
     'rusty_gear_essence','lemon_essence','sunglasses_essence','recycling_essence',
     'dishwasher_essence','cardboard_box_essence','swear_jar_essence','devils_deal_essence'})
assert PURE_GAIN_ESSENCES <= DATA.keys()


def toggle_relevant(item_type, *, disabled=False, taxed=False):
    if item_type in NATIVE_NO_TOGGLE:
        return False
    # A restored externally-disabled passive item must remain recoverable.
    return disabled or taxed or item_type not in PASSIVE_ECONOMY_ITEMS | PURE_GAIN_ESSENCES

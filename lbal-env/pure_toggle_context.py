"""Conservative policy masks, not changes to gameplay or hidden-state lookahead."""
from pure_item_scope import toggle_relevant
from pure_relations import SPAWN

VERSION='context-toggle-v1'
# These ordinary items have no draft/global/counter effect requiring an earlier
# decision when the entire target family is absent. Essences stay conservative.
TARGETS={
 'chicken_coop':frozenset(('chicken','egg','chick')),
 'shedding_season':frozenset(('rabbit',)),
 'quigley_the_wolf':frozenset(('dog',)),
 'dwarven_anvil':frozenset(('dwarf',)),
 'undertaker':frozenset(('spirit',)),
 'watering_can':frozenset(('seed',)),
 'fertilizer':frozenset(('seed',)),
 'grave_robber':frozenset(('urn','big_urn','tomb')),
 'lockpick':frozenset(('lockbox','safe','treasure_chest','mega_chest')),
 'frying_pan':frozenset(('egg',)),
 'guillotine':frozenset(('billionaire',)),
 'holy_water':frozenset(('hex_of_destruction','hex_of_draining','hex_of_emptiness','hex_of_hoarding','hex_of_midas','hex_of_tedium','hex_of_thievery')),
}
SPECIAL=frozenset(('clear_sky','lucky_dice'))

class ToggleContext:
 def __init__(self,obs):
  self.types={s['type'] for s in obs['symbols']}
  owned={i['type'] for i in obs['items']}
  self.permanent=set(obs['persistent']['destroyed_types'])
  # Include disabled generators: this is an over-approximation and another item
  # can be enabled before the spin. Never read pending RNG or hidden reel cells.
  if 'lefty_the_rabbit' in owned:self.types.add('rabbit_fluff')
  if owned & {'compost_heap','compost_heap_essence'}:self.types.add('seed')
  if owned & {'shrine','shrine_essence'}:self.types.add('spirit')
  self.uncertain=bool(self.types & {'time_capsule','miner','item_capsule','hustler','chemical_seven'})
  pending=list(self.types)
  while pending:
   for t in SPAWN.get(pending.pop(),()):
    if t not in self.types:self.types.add(t);pending.append(t)
  # Any unclassified/modded symbols keep choices open instead of guessing.
  from pure_items import CATALOG
  self.uncertain |= bool(self.types-set(CATALOG['symbols']))

 def reason(self,item,taxed=False):
  t=item['type']
  if not toggle_relevant(t,disabled=item['disabled'],taxed=taxed):return 'static_always_on_or_native_forbidden'
  if item['disabled']:return None  # Never trap a disabled item.
  if taxed:return None
  if t.endswith('_essence'):return None
  if t=='clear_sky' and 'clear_sky_essence' in self.permanent:return 'permanent_clear_sky_already_active'
  if self.uncertain:return None
  if t in TARGETS and not self.types & TARGETS[t]:return 'no_possible_trigger_this_spin'
  if t=='clear_sky' and not {'sun','seed'}<=self.types:return 'only_positive_sun_moon_buffs'
  if t=='lucky_dice' and not ({'d3','d5'} & self.types and 'gambler' in self.types):return 'no_dice_gambler_tradeoff'
  return None

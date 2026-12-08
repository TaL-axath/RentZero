"""Scene-free LBAL rules kernel for the agreed training scope (v1.2.24).

Settlement takes an explicit 5x4 board; PureDecisionEnv supplies full-run decisions.
Unsupported content fails closed; player controls live in PureDecisionEnv.
Only Python's standard library is used. No Godot/assets/network are loaded.
"""
from collections import Counter
from dataclasses import asdict, dataclass, replace
import random
import math
from pure_symbol_rules import BASE_EXT, advance_growth, local_effects, consume


class UnsupportedRule(ValueError):
    pass


# Values and effect thresholds checked against the local v1.2.24 scripts.
BASE = dict(empty=0, coin=1, flower=1, pearl=1, cherry=1, cat=1, milk=1,
            mouse=1, cheese=1, bee=1, rain=2, sun=3, cultist=0, diamond=5,
            coal=0, bubble=2, spirit=6, anchor=1, ninja=2, watermelon=4,
            orange=2,bronze_arrow=0,silver_arrow=0,golden_arrow=0,target=2,
            reroll_capsule=0,removal_capsule=0,essence_capsule=-12,lucky_capsule=0,
            rarity_capsule=0,tedium_capsule=0,buffing_powder=0,shiny_pebble=1,rabbit_fluff=2)
BASE.update(BASE_EXT)
from pure_generation import GEN_BASE, GEN_NAMES, RANDOM_NAMES, ADDITIONAL, CARDS, GEMS_KEYS, SPECIAL, STATEFUL, GROUP_GENERATORS, ITEM_GENERATORS, PROTECTION, HISTORICAL, HEXES, BOMBS, CATALOG
BASE.update(GEN_BASE)
BASE.update({t:int(CATALOG['symbols'][t]['value']) for t in RANDOM_NAMES|ADDITIONAL|CARDS|GEMS_KEYS|SPECIAL|STATEFUL|GROUP_GENERATORS|ITEM_GENERATORS|PROTECTION|HISTORICAL|HEXES|BOMBS})
ARROWS = {'bronze_arrow':2,'silver_arrow':3,'golden_arrow':4}
CAPSULES = {'reroll_capsule','removal_capsule','essence_capsule','lucky_capsule',
            'rarity_capsule','tedium_capsule','buffing_powder'}
DIRECTIONS = {1:(-1,-1),2:(0,-1),3:(1,-1),4:(1,0),5:(1,1),6:(0,1),7:(-1,1),8:(-1,0)}


def ray_targets(index, directions):
    targets=[]
    for direction in directions:
        dx,dy=DIRECTIONS[direction]
        x,y=index%5+dx,index//5+dy
        while 0<=x<5 and 0<=y<4:
            targets.append(y*5+x)
            x+=dx; y+=dy
    return targets
ORDER = tuple(y * 5 + x for x in range(5) for y in range(4))
NEIGHBORS = tuple(tuple(j for j in range(20) if j != i
                        and abs(i % 5 - j % 5) <= 1 and abs(i // 5 - j // 5) <= 1)
                  for i in range(20))


@dataclass(frozen=True)
class Symbol:
    type: str
    times_displayed: int = 0
    times_coins_given: int = 0
    permanent_bonus: int = 0
    permanent_multiplier: int | float = 1
    saved_value: int = 0

    def rule_state(self):
        result=asdict(self)
        if not self.saved_value:result.pop('saved_value')
        return result

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(value)
        return cls(**value)  # Reject unknown state fields instead of ignoring them.


@dataclass(frozen=True)
class Event:
    phase: str
    kind: str
    source: int
    target: int
    amount: int | str


@dataclass
class Settlement:
    income: int
    board: tuple[Symbol, ...]
    payouts: tuple[int, ...]
    events: tuple[Event, ...]
    items: tuple = ()
    resources: dict | None = None
    item_income: int = 0
    forced_rarities: tuple = ()
    directions: dict | None = None
    rarity_multiplier: float = 1.0
    generated: tuple = ()
    history: dict | None = None
    draft_effect: str | None = None
    persistent: dict | None = None
    new_bonuses: tuple = ()
    pending_choices: tuple = ()
    extra_spins: int = 0

    def as_dict(self):
        return asdict(self)


def settle(board, *, items=(), trace=True, rng=None, directions=None, rent_paid=0, history=None, spins_left=2, persistent=None, pre_credits=None, context=None):
    """Settle one already-drawn board. Does not charge spin cost or collect rent.

    Original destruction rewards are broadcast: two adjacent cats BOTH receive
    +9 from one milk. The milk still contributes its own payout this spin.
    This is deliberately not modeled as a first-consumer-wins resource.
    """
    from pure_items import ItemRules, GROUPS
    item_rules = ItemRules(items, UnsupportedRule)
    if len(board) != 20:
        raise ValueError('Expected exactly 20 row-major board cells')
    cells = [Symbol.parse(s) for s in board]
    supplied_directions = directions or {}
    rng = rng if rng is not None else random.Random()
    for index,ds in supplied_directions.items():
        if type(index) is not int or not 0<=index<20 or cells[index].type not in ARROWS:
            raise ValueError('Direction override must refer to an arrow cell')
        expected=2 if item_rules.count('quiver') or item_rules.count('quiver_essence') else 1
        if len(ds)!=expected or len(set(ds))!=expected or any(type(d) is not int or d not in DIRECTIONS for d in ds):
            raise ValueError('Arrow needs distinct valid directions matching quiver state')
    for s in cells:
        if s.type not in BASE:
            raise UnsupportedRule(f'Unsupported symbol: {s.type}')
        if any(type(v) is not int for v in (s.times_displayed, s.times_coins_given,
                                           s.permanent_bonus,s.saved_value)):
            raise UnsupportedRule('Only integer persistent modifiers are validated')
        if type(s.permanent_multiplier) not in (int,float) or not math.isfinite(s.permanent_multiplier):raise ValueError('Invalid permanent multiplier')
        if min(s.times_displayed, s.times_coins_given, s.permanent_multiplier,s.saved_value) < 0:
            raise ValueError('Negative counter or multiplier')
        if s.permanent_multiplier == 0:
            raise UnsupportedRule('Zero permanent multiplier is not validated')
        if s.type == 'empty' and (s.permanent_bonus or s.permanent_multiplier != 1):
            raise UnsupportedRule('Modified empty cells are not supported')
    from pure_generation import settle_generated
    return settle_generated(cells, items=items, trace=trace, rng=rng, directions=directions,
                            rent_paid=rent_paid,history=history,spins_left=spins_left,
                            persistent=persistent,pre_credits=pre_credits,context=context)


def draw_board(inventory, rng):
    """Original five-reel layout and offscreen-symbol replacement of empties."""
    from pure_shuffle import draw_inventory
    return draw_inventory(len(inventory),rng)


RENTS_FLOOR1 = (25, 50, 100, 150, 225, 300, 350, 425, 575, 625, 675, 777)


class PureRun:
    """Floor 1-20 settlement runner with externally supplied choices.

    Use PureDecisionEnv for draft/actions. add_symbol is a fixture/control API,
    not an unrestricted legal game action. Never evaluate real winrate here.
    """
    def __init__(self, seed=0, floor=1, bossfight=False):
        self.inventory = [Symbol(t) for t in ('cat', 'coin', 'flower', 'pearl', 'cherry')]
        from pure_floors import floor_rules
        self.floor=floor;self.floor_rules=floor_rules(floor)
        self.inventory.extend(Symbol('dud') for _ in range(self.floor_rules['initial_duds']))
        self.rng = random.Random(seed)
        from pure_boss import Landlord
        self.boss=Landlord(floor,self.rng);self.bossfight=bossfight
        self.coins = 1
        self.spins = self.rent_paid = 0
        self.spins_left = 5
        self.phase = 'spin'
        self.items = []
        self.resources = dict(rerolls=0,removals=0,essences=0)
        self.history = dict(destroyed=[],removed=[])
        self.persistent = dict(bonuses=[],destroyed_items=[],destroyed_types=[],pepper_acquisitions=0)

    @property
    def rent(self):
        return self.floor_rules['rents'][self.rent_paid] if self.rent_paid<12 else 500*(self.rent_paid-10)

    def add_symbol(self, symbol):
        s = Symbol.parse(symbol)
        if s.type not in BASE or s.type == 'empty':
            raise UnsupportedRule(f'Cannot add {s.type}')
        if self.phase != 'choose_symbol':
            raise ValueError('Not at symbol choice')
        self.acquire_symbols([s])
        self.phase = 'spin'

    def acquire_symbols(self,symbols):
        from pure_actions import symbol_added
        parsed=[self.new_symbol(s) for s in symbols]
        self.inventory.extend(parsed)
        self.items,income,resources=symbol_added(self.items,self.persistent,[s.type for s in parsed])
        self.coins+=income
        for k,n in resources.items():self.resources[k]+=n

    def new_symbol(self, symbol):
        from pure_persistent import apply_bonuses
        return apply_bonuses(Symbol.parse(symbol),self.persistent['bonuses'])

    def skip(self):
        if self.phase != 'choose_symbol':
            raise ValueError('Not at symbol choice')
        self.phase = 'spin'

    def remove_symbol(self, index):
        if self.phase!='spin' or self.resources['removals']<1+int(self.boss.rules.has(25)):
            raise ValueError('Cannot remove in current state')
        if type(index) is not int or not 0<=index<len(self.inventory):raise ValueError('Invalid symbol index')
        if not self.boss.rules.removable(self.inventory[index].type):raise ValueError('Symbol cannot be removed')
        removed=self.inventory.pop(index);self.resources['removals']-=1+int(self.boss.rules.has(25))
        self.history['removed'].append(removed.type)
        from pure_actions import spend_trigger
        self.items,income=spend_trigger(self.items,self.persistent,'spend_removal_token');self.coins+=income
        if removed.type=='oyster':self.acquire_symbols(['pearl'])
        elif removed.type=='sand_dollar':self.coins+=CATALOG['symbols'][removed.type]['values'][0]
        elif removed.type in ('jellyfish','pufferfish'):
            self.resources['removals' if removed.type=='jellyfish' else 'rerolls']+=CATALOG['symbols'][removed.type]['values'][0]
        return removed

    def prepare_spin(self, *, indices=None):
        if self.phase != 'spin' or self.coins < 1:
            raise ValueError('Cannot spin in current state')
        from pure_pre_spin import pre_spin
        self.inventory,self.items,pre_credits,removed=pre_spin(self.inventory,self.items,self.boss.rules)
        self.history['removed'].extend(removed)
        period=self.floor_rules['dud_period']
        if period and self.rent_paid<12 and self.spins>0 and self.spins%period==0:
            self.inventory.append(self.new_symbol('dud'))
            pre_credits['brown_pepper']=pre_credits.get('brown_pepper',0)+sum(i.count for i in self.items if i.type=='brown_pepper' and not i.disabled)
        from pure_shuffle import draw_inventory
        if indices is None:mapping,reels=draw_inventory(len(self.inventory),self.rng,with_reels=True)
        else:mapping=tuple(indices);reels=None
        selected = [i for i in mapping if i is not None]
        if len(mapping) != 20 or len(selected) != len(set(selected)) or any(
                type(i) is not int or not 0 <= i < len(self.inventory) for i in selected):
            raise ValueError('Invalid inventory index layout')
        if len(selected) != min(20, len(self.inventory)):
            raise ValueError('Layout must display min(20, inventory size) symbols')
        self.pending_spin=dict(mapping=mapping,reels=reels,pre_credits=pre_credits)
        self.coins-=1
        self.phase='board_modify'
        return mapping

    def spin(self, *, indices=None, trace=False):
        self.prepare_spin(indices=indices)
        return self.complete_spin(trace=trace)

    def complete_spin(self, *, trace=False, board_multipliers=()):
        if self.phase!='board_modify' or not getattr(self,'pending_spin',None):raise ValueError('No drawn spin')
        mapping=self.pending_spin['mapping'];pre_credits=self.pending_spin['pre_credits']
        selected=[i for i in mapping if i is not None]
        self.pending_spin=None
        result = settle([self.inventory[i] if i is not None else 'empty' for i in mapping], items=self.items, trace=trace,rng=self.rng,rent_paid=self.rent_paid,history=self.history,spins_left=self.spins_left,persistent=self.persistent,pre_credits=pre_credits,context=dict(board_multipliers=board_multipliers,resources=self.resources,inventory=self.inventory,coins=self.coins,rent=self.rent,spins=self.spins,fine_print=self.boss.fine_print,boss_hp=self.boss.hp if self.boss.active else None))
        self.history=result.history
        self.persistent=result.persistent
        from pure_persistent import apply_bonuses
        updated = [s if i in selected else apply_bonuses(s,result.new_bonuses) for i,s in enumerate(self.inventory)]
        for pos, index in enumerate(mapping):
            if index is not None:
                updated[index] = result.board[pos]
            elif result.board[pos].type!='empty':
                updated.append(result.board[pos])
        updated.extend(result.generated)
        self.inventory = [s for s in updated if s.type != 'empty']
        self.items = list(result.items)
        for key,value in result.resources.items():
            self.resources[key] += value
        self.coins += result.income
        self.spins += 1+int(result.extra_spins>0)
        self.spins_left += result.extra_spins - 1
        if self.spins_left == 0:
            self.phase = 'rent_due' if self.coins >= self.rent else 'game_over'
        elif self.coins <= 0:
            self.phase = 'game_over'
        else:
            self.phase = 'choose_symbol'
        self.boss.damage(result.income,self)
        return result

    def pay_rent(self, *, waived=False):
        if self.phase != 'rent_due':
            raise ValueError('Rent is not due/payable')
        if not waived:
            if self.coins<self.rent:raise ValueError("Insufficient rent")
            self.coins -= self.rent
        self.rent_paid += 1
        if self.rent_paid == len(RENTS_FLOOR1):
            if self.bossfight:
                self.boss.active=True;self.spins_left=10;self.phase='choose_symbol'
            else:self.phase='won'
        else:
            self.spins_left = 5 + self.rent_paid // 2 if self.rent_paid<12 else 10
            self.phase = 'choose_symbol'

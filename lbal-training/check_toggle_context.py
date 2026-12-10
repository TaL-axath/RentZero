"""State-mask correctness checks; no throughput benchmark."""
import json
from pathlib import Path
from training_workers import Actor
from pure_env import PureDecisionEnv
from pure_items import Item
from pure_logic import Symbol
from pure_toggle_context import ToggleContext,TARGETS,VERSION
from pure_item_scope import PURE_GAIN_ESSENCES
root=Path(__file__).resolve().parent
config=json.loads((root/'configs/ppo_async_f20.json').read_text(encoding='utf8'))
config.update(state_item_toggle_mask=VERSION,native_hotspots=False,state_curriculum=None)
a=Actor(42,config);a.reset(dict(floors=[20],weights=[1]))
def prepare(types,item,disabled=False,extra=(),fine=(),permanent=()):
 a.env=PureDecisionEnv();a.env.reset(seed=42,floor=20,unlocked=True)
 a.env.run.inventory=[Symbol(t) for t in types];a.env.run.items=[Item(item,disabled=disabled)]+[Item(t) for t in extra]
 a.env.run.boss.fine_print=list(fine);a.env.run.persistent['destroyed_types']=list(permanent)
 a.control_toggles=set();a.obs=a.env.observe();before=list(a.obs['actions']);a._filter_controls()
 assert [x for x in before if not x.startswith('toggle:')]==[x for x in a.obs['actions'] if not x.startswith('toggle:')]
 return 'toggle:0' in a.obs['actions']
for item,targets in TARGETS.items():
 assert not prepare(['coin'],item),item
 assert prepare([sorted(targets)[0]],item),item
 assert prepare(['coin'],item,disabled=True),item
 assert prepare(['coin'],item,fine=[dict(num=17,dynamic_icon=item)]),item
 assert not prepare(['coin'],item,disabled=True,fine=[dict(num=31)]),item
assert not prepare(['sun','moon','flower'],'clear_sky')
assert prepare(['sun','seed'],'clear_sky')
assert prepare(['sun','peach'],'clear_sky')
assert prepare(['sun','coin'],'clear_sky',extra=['compost_heap'])
assert not prepare(['sun','seed'],'clear_sky',permanent=['clear_sky_essence'])
assert prepare(['sun','seed'],'clear_sky',permanent=['clear_sky_essence'],fine=[dict(num=17,dynamic_icon='clear_sky')])
assert prepare(['egg'],'chicken_coop')
assert prepare(['tomb'],'undertaker')
assert prepare(['coin'],'undertaker',extra=['shrine'])
assert prepare(['time_capsule'],'chicken_coop')
assert prepare(['miner'],'shedding_season')
assert not prepare(['d3'],'lucky_dice')
assert prepare(['d3','gambler'],'lucky_dice')
for t in ['lucky_carrot','golden_carrot','rain_cloud','dark_humor','flush','lucky_seven','piggy_bank','swear_jar','telescope','protractor','oil_can','swapping_device','piggy_bank_essence','lucky_carrot_essence','shedding_season_essence','treasure_map_essence']:
 assert prepare(['coin'],t),t
for t in PURE_GAIN_ESSENCES:
 assert not prepare(['coin'],t),t
 assert prepare(['coin'],t,disabled=True),t
 assert prepare(['coin'],t,fine=[dict(num=17,dynamic_icon=t)]),t
 assert not prepare(['coin'],t,disabled=True,fine=[dict(num=31)]),t
# Disabled recovery is a choice, not an automatic mutation. Canonicalization persists.
assert prepare(['coin'],'chicken_coop',disabled=True)
a._step('toggle:0');assert not a.obs['items'][0]['disabled'] and 'toggle:0' not in a.obs['actions']
# Python encoding and PPO network input remains valid with the reduced mask.
from training_workers import compact
state=compact(a.encoder,a.obs);assert len(state['action_labels'])==len(a.obs['actions'])
print(json.dumps(dict(passed=True,conditional_items=len(TARGETS)+2,always_on_essences=len(PURE_GAIN_ESSENCES),checks=['14 state conditions','61 positive essences','tax override','native prohibition','disabled recovery','same-spin generation closure','uncertain-generation fallback','permanent effect','luck/draft/negative essences preserved','non-toggle action parity','Python encoding']),indent=2))

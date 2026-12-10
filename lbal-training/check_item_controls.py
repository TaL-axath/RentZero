"""Scope, migration, native parity and anti-cycle regression checks."""
import argparse,copy,json,math
from pathlib import Path
import numpy as np
import torch
from training_model import StateEncoder,PolicyValueNet,tensor_batch,toggle_policy_logits
from training_workers import Actor,compact
from pure_items import Item,DATA
from pure_env import PureDecisionEnv
from pure_item_scope import *
from pure_fine_print import FinePrint
from migrate_item_controls import migrate
from item_control_training import item_control_entropy


def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 torch.set_num_threads(2)
 source=torch.load(a.checkpoint,map_location='cpu',weights_only=True);blob=migrate(source)
 config=dict(blob['config'],native_hotspots=False,state_curriculum=None)
 actor=Actor(333,config);actor.reset({'floors':[20],'weights':[1]})
 def prepare(items):
  actor.env=PureDecisionEnv();actor.env.reset(seed=42,floor=20,unlocked=True)
  actor.env.run.items=[Item.parse(x) for x in items];actor.control_toggles=set();actor.obs=actor.env.observe();actor._filter_controls()
 prepare(['pool_ball','green_pepper','piggy_bank','zaroffs_contract','shedding_season','pool_ball_essence'])
 assert all(x not in actor.obs['actions'] for x in ['toggle:0','toggle:1'])
 assert all(x in actor.obs['actions'] for x in ['toggle:2','toggle:3','toggle:4','use:2'])
 assert 'toggle:5' not in actor.obs['actions']
 before=copy.deepcopy(actor.obs);actor._step('toggle:2')
 assert actor.obs['items'][2]['disabled'] and 'toggle:2' not in actor.obs['actions'] and 'use:2' not in actor.obs['actions']
 try:actor._step('toggle:2')
 except ValueError:pass
 else:raise AssertionError('Repeated toggle accepted')
 actor._step('toggle:3');assert 'toggle:2' not in actor.obs['actions']
 prepare(['rain_cloud','dark_humor','quigley_the_wolf','dwarven_anvil','chicken_coop'])
 assert all('toggle:'+str(i) in actor.obs['actions'] for i in range(5))
 actor.env.run.phase='choose_symbol';actor.env.offer=dict(kind='symbols',cards=['coin'],constraint={})
 actor.obs=actor.env.observe();actor._filter_controls();assert not any(a.startswith('toggle:') for a in actor.obs['actions'])
 prepare([Item('void_portal',disabled=True)]);actor.env.run.history['destroyed']=['coin']*7;actor.obs=actor.env.observe();actor._filter_controls();actor._step('toggle:0');assert actor.obs['items'][0]['saved_value']==7
 prepare([Item('pool_ball',disabled=True)]);assert 'toggle:0' in actor.obs['actions'];actor._step('toggle:0');assert not actor.obs['items'][0]['disabled']
 prepare(['green_pepper']);actor.env.run.boss.fine_print=[dict(num=17,dynamic_icon='green_pepper')]
 actor.obs=actor.env.observe();actor._filter_controls();assert 'toggle:0' in actor.obs['actions']
 actor.env.run.boss.fine_print.append(dict(num=31));actor.obs=actor.env.observe();actor._filter_controls();assert 'toggle:0' not in actor.obs['actions']
 for t in EXTRA_OPERATION_ITEMS:
  env=PureDecisionEnv();env.reset(seed=42,floor=20,unlocked=True);env.run.phase='choose_item';env.offer=dict(kind='items',cards=[t,'pool_ball'],constraint={})
  obs=env.observe();assert 'pick:0' in obs['actions'] and 'pick:1' in obs['actions'] and 'skip' in obs['actions']
  assert obs['cards'][0]['type']==t and obs['cards'][0]['selectable']
 for t in ['piggy_bank','swear_jar']:
  prepare([Item(t,saved_value=10)]);actor.env.run.phase='rent_due';actor.env.run.spins_left=0;actor.env.run.coins=0;actor.obs=actor.env.observe();actor._filter_controls()
  actor._step('use:0');assert actor.obs['coins']>=25 and 'pay_rent' in actor.obs['actions']
 e0=StateEncoder();old=PolicyValueNet(e0,source['config']['model']).eval();old.load_state_dict(source['model'])
 e1=StateEncoder();new=PolicyValueNet(e1,blob['config']['model']).eval();new.load_state_dict(blob['model'])
 for e in [e0,e1]:e.relation_features=True;e.economic_features=True;e.array_only=True
 states=[]
 prepare([Item(t) for t in sorted(PASSIVE_ECONOMY_ITEMS)]+[Item('piggy_bank'),Item('zaroffs_contract',disabled=True)])
 obs=actor.obs
 s0=compact(e0,obs);s1=compact(e1,obs)
 col=e1.columns['disabled'];assert int(s0['_arrays']['value_mask'][:,col].sum()-s1['_arrays']['value_mask'][:,col].sum())==len(PASSIVE_ECONOMY_ITEMS)
 b0=tensor_batch(e0,[s0],'cpu');b1=tensor_batch(e1,[s1],'cpu')
 with torch.no_grad():o0=old(b0);o1=new(b1)
 mask=b1['action_kinds']!=e1.action_kinds['toggle']
 difference=float((o0['logits'][mask].softmax(0)-o1['logits'][mask].softmax(0)).abs().max())
 assert difference<2e-5,difference
 assert torch.allclose(o0['values'],o1['values'],atol=2e-5)
 p_toggle=float(o1['logits'].softmax(-1)[~mask].sum());assert abs(p_toggle-.001)<1e-6
 from native_hotspots import encoder
 en=encoder();en.item_control_scope=SCOPE_VERSION;en.array_only=True;en.relation_features=True;en.economic_features=True
 sn=compact(en,obs)
 for k,v in s1['_arrays'].items():assert np.array_equal(v,sn['_arrays'][k]),k
 for k in ('relations','relation_mask','economics','economic_mask'):assert np.array_equal(s1[k],sn[k]),k
 # Gate entropy gradient must be independent of how many item toggles exist.
 gradients=[]
 for n in [1,5,80]:
  logits=torch.zeros(1,n+2);legal=torch.ones_like(logits,dtype=torch.bool);kinds=torch.tensor([[1,1]+[2]*n]);gate=torch.tensor([[math.log(.001/.999)]],requires_grad=True)
  gated=toggle_policy_logits(logits,gate,kinds==2,legal)
  bonus=item_control_entropy(gated,kinds,legal,2,torch.tensor([.016]));bonus.backward();gradients.append(gate.grad.item())
 assert max(gradients)-min(gradients)<1e-7,gradients
 # Every unchanged parameter and its optimizer moments are preserved.
 for k,v in source['model'].items():
  if not k.startswith('toggle_gate.'):assert torch.equal(v,blob['model'][k]),k
 optimizer=torch.optim.AdamW(new.parameters());optimizer.load_state_dict(blob['optimizer'])
 loss=-new(b1)['logits'][~mask].mean();optimizer.zero_grad();loss.backward();assert new.toggle_gate.bias.grad.item()<0;optimizer.step()
 report=dict(passed=True,passive_economy_items=len(PASSIVE_ECONOMY_ITEMS),native_no_toggle=len(NATIVE_NO_TOGGLE),extra_operation_items=sorted(EXTRA_OPERATION_ITEMS),source_update=source['update'],initial_total_toggle_probability=p_toggle,conditional_policy_max_difference=difference,native_parity=True,entropy_gate_gradients=gradients,checks=['tax and no-toggle fine print','disabled passive recovery','canonical no cycles','manual rent rescue','unchanged ordinary policy and value','optimizer migration and backward','no excluded picks or replacement redraw'])
 Path(a.output).write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report))

if __name__=='__main__':main()

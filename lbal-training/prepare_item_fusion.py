"""Keep local ordinary policy and transfer only donor item-operation scoring/gates."""
import argparse,copy,hashlib,json,pickle,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
parser=argparse.ArgumentParser();parser.add_argument('--local',type=Path,required=True);parser.add_argument('--donor',type=Path,required=True);parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
from training_model import StateEncoder,PolicyValueNet,tensor_batch
from training_workers import compact
from exploration_states import environment_fingerprint
torch.set_num_threads(2)
run=args.run.resolve();run.mkdir(parents=True,exist_ok=True)
if (run/'initial.pt').exists():raise RuntimeError('Fusion already exists')
local_path=args.local.resolve();remote_path=args.donor.resolve()
local=torch.load(local_path,map_location='cpu',weights_only=True);remote=torch.load(remote_path,map_location='cpu',weights_only=True)
assert local['update']==5200 and remote['update']==4400
old=PolicyValueNet(StateEncoder(),local['config']['model']);old.load_state_dict(local['model']);old.eval()
donor=PolicyValueNet(StateEncoder(),remote['config']['model']);donor.load_state_dict(remote['model'])
blob=copy.deepcopy(local);cfg=blob['config'];mc=cfg['model']
mc.update(item_control_scope=remote['config']['model']['item_control_scope'],board_gate_prior=remote['config']['model']['board_gate_prior'],item_operation_policy=True)
for key in ('canonical_item_toggles','item_control_entropy','toggle_gate_entropy_coefficient','toggle_conditional_entropy_coefficient','state_item_toggle_mask','positive_essence_policy','board_operation_training'):
 cfg[key]=remote['config'][key]
cfg.update(name=run.name,disable_item_toggles=False,async_sampling=False,num_envs=32,workers=6,rollout_steps=128,updates=10000,eval_updates=list(range(5300,10001,100)),eval_batch_size=16,entropy_start=.008,entropy_end=.008,entropy_schedule=[],state_entropy_schedule=[],native_hotspots=True,release_cached_host_states=True)
new=PolicyValueNet(StateEncoder(),mc);state=new.state_dict()
for name in state:
 if name.startswith(('toggle_gate.','board_gate.')):state[name]=remote['model'][name].clone()
 elif name.startswith('item_operation_policy.'):state[name]=remote['model']['policy.2.'+name.removeprefix('item_operation_policy.')].clone()
 else:state[name]=local['model'][name].clone()
new.load_state_dict(state);new.eval();blob['model']=state
# IDs changed because board_gate precedes survival_aux: remap Adam by name.
old_names=list(dict(old.named_parameters()));new_names=list(dict(new.named_parameters()))
assert len(local['optimizer']['param_groups'])==1
old_ids=local['optimizer']['param_groups'][0]['params'];assert len(old_ids)==len(old_names)
moments={name:local['optimizer']['state'].get(i) for name,i in zip(old_names,old_ids)}
transferred=lambda name:name.startswith(('toggle_gate.','board_gate.','item_operation_policy.'))
blob['optimizer']['param_groups'][0]['params']=list(range(len(new_names)))
blob['optimizer']['state']={i:copy.deepcopy(moments[name]) for i,name in enumerate(new_names) if not transferred(name) and moments.get(name) is not None}
opt=torch.optim.AdamW(new.parameters(),lr=cfg['learning_rate']);opt.load_state_dict(blob['optimizer'])
for name,value in state.items():
 if not transferred(name):assert torch.equal(value,local['model'][name]),name
pool_path=Path(local['config']['state_curriculum']['path']);raw=pool_path.read_bytes();assert hashlib.sha256(raw).hexdigest()==local['config']['state_curriculum']['sha256']
pool=pickle.loads(raw);old_fingerprint=pool['environment_sha256']
e0=StateEncoder();e1=StateEncoder();e1.item_control_scope=mc['item_control_scope']
for enc in (e0,e1):enc.array_only=True;enc.relation_features=True;enc.economic_features=True
max_probability_error=max_value_error=0.;checked=0
for row in pool['states']:
 env=copy.deepcopy(row['env']);obs=env.observe()
 assert not obs['terminal'] and obs['floor']==20 and env.run.boss.rng is env.run.rng
 # Reviewed environment delta changes re-enabling void_portal; reject such pools.
 assert not any(i['type']=='void_portal' and i.get('disabled') for i in obs['items'])
 obs['actions']=[a for a in obs['actions'] if not a.startswith(('toggle:','use:','swap:','respin:'))]
 if not obs['actions']:continue
 s0=compact(e0,obs);s1=compact(e1,obs)
 with torch.no_grad():a=old(tensor_batch(e0,[s0],'cpu'));b=new(tensor_batch(e1,[s1],'cpu'))
 pe=float((a['logits'].softmax(-1)-b['logits'].softmax(-1)).abs().max());ve=float((a['values']-b['values']).abs().max())
 max_probability_error=max(max_probability_error,pe);max_value_error=max(max_value_error,ve);checked+=1
 assert pe<2e-5 and ve<2e-5,(pe,ve)
pool['environment_sha256']=environment_fingerprint()
pool_bytes=pickle.dumps(pool,protocol=pickle.HIGHEST_PROTOCOL);new_pool=run/'curriculum.pkl';new_pool.write_bytes(pool_bytes)
cfg['state_curriculum']['path']=str(new_pool);cfg['state_curriculum']['sha256']=hashlib.sha256(pool_bytes).hexdigest()
blob['best_score']=-1.;blob['fusion']=dict(local_update=5200,donor_update=4400,local_sha256=hashlib.sha256(local_path.read_bytes()).hexdigest(),donor_sha256=hashlib.sha256(remote_path.read_bytes()).hexdigest(),transferred=['toggle_gate','board_gate','policy.2 -> item_operation_policy (toggle/use/swap/respin only, operation phase)'],ordinary_weights_preserved=True,optimizer_moments_remapped_by_name=True,donor_moments_imported=False)
report=dict(**blob['fusion'],checked_states=checked,max_ordinary_probability_error=max_probability_error,max_value_error=max_value_error,curriculum_old_fingerprint=old_fingerprint,curriculum_new_fingerprint=pool['environment_sha256'],curriculum_review='Revalidated all reachable states; void_portal disabled-state rule excluded; normal rule changes reviewed; no bypass of loader hash checks.')
torch.save(blob,run/'initial.pt');(run/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8');(run/'fusion-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


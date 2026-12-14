"""Migrate capacity-v1 in place in model order. Only the prior changes shape."""
import json,sys,torch
from pathlib import Path
from training_model import PolicyValueNet,StateEncoder
from frozen_board import public_config
from rent_features import VERSION

def migrate(blob):
    cfg=blob['config'];mc=cfg['model']
    if mc['removal_timing']['version']!='capacity-v1':raise ValueError('Expected v1')
    timing=dict(version='capacity-v2',within=.02,over=mc['removal_timing']['over'])
    newcfg=dict(cfg,model=dict(mc,removal_timing=timing,rent_budget=VERSION,action_rent='selected-v1'),
                removal_gate_entropy_coefficient=dict(within=.001,over=.003),
                action_rent_coefficient=.05,rent_migration_after=blob['update'])
    old=PolicyValueNet(StateEncoder(),mc);old.load_state_dict(blob['model'])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261214)
        new=PolicyValueNet(StateEncoder(),newcfg['model'])
    names=list(dict(old.named_parameters()));updated=list(dict(new.named_parameters()))
    key='removal_timing.prior.weight';idx=names.index(key)
    state=dict(blob['model'])
    state[key]=new.removal_timing.prior.weight.detach().clone()
    state[key][:,1]=blob['model'][key][:,2]
    missing,unexpected=new.load_state_dict(state,strict=False)
    if (unexpected or updated[:len(names)]!=names or set(updated[len(names):])!=set(missing)
        or not all(k.startswith(('removal_timing.within.','budget_state.','budget_action.','action_rent.')) for k in missing)):
        raise ValueError('Unexpected migration layout')
    opt=blob['optimizer'];group,=opt['param_groups']
    if group['params']!=list(range(len(names))):raise ValueError('Noncanonical optimizer IDs')
    moments=dict(opt['state'])
    if idx in moments:
        moments[idx]={k:(torch.stack((torch.zeros_like(v[:,0]),v[:,2]),1) if torch.is_tensor(v) and v.ndim==2 else v)
                      for k,v in moments[idx].items()}
    opt=dict(opt,state=moments,param_groups=[dict(group,params=list(range(len(updated))))])
    torch.optim.AdamW(new.parameters()).load_state_dict(opt)
    return dict(blob,model=new.state_dict(),config=newcfg,optimizer=opt)

if __name__=='__main__':
    src,dst,config=map(Path,sys.argv[1:])
    if len({x.resolve() for x in (src,dst,config)})!=3 or dst.exists() or config.exists():
        raise SystemExit('Provide distinct unused output paths for the checkpoint and configuration.')
    b=migrate(torch.load(src,map_location='cpu',weights_only=True))
    if not Path(__file__).with_name('native-hotspots-manifest.json').exists():
        b['config']['native_hotspots']=False
    torch.save(b,dst)
    config.write_text(json.dumps(public_config(b['config']),indent=2,ensure_ascii=False),encoding='utf8')
    print(b['update'],b['optimizer_steps_total'],b['config']['model']['removal_timing'])

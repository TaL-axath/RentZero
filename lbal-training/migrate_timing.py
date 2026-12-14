"""Append a main-policy charge decision, preserving the frozen proposer and AdamW."""
import json,sys
from pathlib import Path
import torch
from frozen_board import controller,public_config
from training_model import StateEncoder,PolicyValueNet


def migrate(blob):
    cfg=blob['config']
    if cfg['model'].get('essence_timing'):raise ValueError('Already migrated')
    cfg=dict(cfg,model=dict(cfg['model'],essence_timing='gain-v1'))
    return append_heads(blob,cfg,('timing.','timing_prior.','timing_context.'))


def append_heads(blob,cfg,prefixes):
    controller(cfg)
    old=PolicyValueNet(StateEncoder(),blob['config']['model'])
    old.load_state_dict(blob['model'],strict=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261214)
        new=PolicyValueNet(StateEncoder(),cfg['model'])
    missing,unexpected=new.load_state_dict(blob['model'],strict=False)
    names=list(dict(old.named_parameters()))
    updated=list(dict(new.named_parameters()))
    if (unexpected or updated[:len(names)]!=names or set(updated[len(names):])!=set(missing)
        or not missing or not all(k.startswith(prefixes) for k in missing)):
        raise ValueError('Unexpected parameter layout')
    opt=blob['optimizer']
    group,=opt['param_groups']
    if group['params']!=list(range(len(names))):raise ValueError('Expected canonical optimizer IDs')
    opt=dict(opt,param_groups=[dict(group,params=list(range(len(updated))))])
    torch.optim.AdamW(new.parameters()).load_state_dict(opt)
    return dict(blob,model=new.state_dict(),config=cfg,optimizer=opt)


if __name__=='__main__':
    src,dst,config=map(Path,sys.argv[1:])
    b=migrate(torch.load(src,map_location='cpu',weights_only=True))
    torch.save(b,dst)
    config.write_text(json.dumps(public_config(b['config']),indent=2,ensure_ascii=False),encoding='utf8')
    print(b['update'],b['optimizer_steps_total'],b['config']['board_specialist'])

"""Preserve the target policy and learn the removal timing in a separate head."""
import json,sys
from pathlib import Path
import torch
from frozen_board import public_config
from migrate_timing import append_heads
from removal_policy import VERSION


def migrate(blob):
    cfg=blob['config']
    if cfg['model'].get('removal_timing'):raise ValueError('Already migrated')
    priors=dict(version=VERSION,under=.15,full=.30,over=.90)
    cfg=dict(cfg,model=dict(cfg['model'],removal_timing=priors),removal_gate_entropy_coefficient=.012)
    return append_heads(blob,cfg,('removal_timing.',))


if __name__=='__main__':
    src,dst,config=map(Path,sys.argv[1:])
    b=migrate(torch.load(src,map_location='cpu',weights_only=True))
    torch.save(b,dst)
    config.write_text(json.dumps(public_config(b['config']),indent=2,ensure_ascii=False),encoding='utf8')
    print(b['update'],b['optimizer_steps_total'],b['config']['model']['removal_timing'])

"""Warm-start symbol branch selection from an existing policy and optimizer."""
import json,sys
from pathlib import Path
import torch
from migrate_timing import append_heads
from frozen_board import public_config
from symbol_policy import VERSION

def migrate(blob):
    cfg=blob['config']
    if cfg['model'].get('symbol_gate'):raise ValueError('Already migrated')
    cfg=dict(cfg,model=dict(cfg['model'],symbol_gate=VERSION),symbol_gate_after=blob['update'])
    b=append_heads(blob,cfg,('symbol_gate.',))
    for k in b['model']:
        if k.startswith('symbol_gate.scorer.'):
            b['model'][k]=blob['model']['policy.0.'+k.removeprefix('symbol_gate.scorer.')].clone()
    return b

if __name__=='__main__':
    src,dst,config=map(Path,sys.argv[1:])
    if len({x.resolve() for x in (src,dst,config)})!=3 or dst.exists() or config.exists():
        raise SystemExit('Use distinct unused destination paths.')
    b=migrate(torch.load(src,map_location='cpu',weights_only=True))
    if not Path(__file__).with_name('native-hotspots-manifest.json').exists():
        b['config']['native_hotspots']=False
    torch.save(b,dst)
    config.write_text(json.dumps(public_config(b['config']),indent=2,ensure_ascii=False),encoding='utf8')
    print(b['update'],b['optimizer_steps_total'],b['config']['model']['symbol_gate'])

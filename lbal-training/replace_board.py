"""Replace a frozen proposal model without changing any PPO weights, steps or moments."""
import json,sys,hashlib
from pathlib import Path
import torch
from frozen_board import export_expert,controller,public_config
from refresh_board import COUNT


def replace(blob,path,comparison):
    cfg=blob['config']
    if cfg['model'].get('essence_timing')!='gain-v1':raise ValueError('Main model must control essence timing')
    controller(cfg)
    check=json.loads(comparison.read_bytes())
    if check['weights']!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError('Wrong candidate')
    candidate=torch.load(path,weights_only=True,map_location='cpu')
    if candidate['previous']!=cfg['board_specialist']:raise ValueError('Unexpected incumbent')
    if (candidate['objective']!='income-only-paired-v2' or candidate['source']!=check['source']
        or candidate['step']!=check['step']):raise ValueError('Inconsistent comparison')
    spec,raw=export_expert(path)
    spec.update(source_update=candidate['update'],objective=candidate['objective'])
    new=dict(cfg,board_specialist=spec,_board_weights=raw)
    expert=controller(new)
    if torch.count_nonzero(expert.context[0].weight[:,COUNT]):raise ValueError('Counter is not neutral')
    return dict(blob,config=new)


if __name__=='__main__':
    src,path,comparison,dst,config=map(Path,sys.argv[1:])
    ck=torch.load(src,weights_only=True,map_location='cpu')
    out=replace(ck,path,comparison)
    torch.save(out,dst)
    tested=torch.load(dst,weights_only=True,map_location='cpu')
    controller(tested['config'])
    for key in ('model','optimizer','update','steps','optimizer_steps_total','policy_version'):
        torch.testing.assert_close(ck[key],tested[key],rtol=0,atol=0)
    config.write_text(json.dumps(public_config(out['config']),indent=2,ensure_ascii=False),encoding='utf8')
    print(out['update'],out['optimizer_steps_total'],out['config']['board_specialist'])

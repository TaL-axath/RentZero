"""Frozen board controller. PPO checkpoints include the weights they depend on."""
from functools import lru_cache
import hashlib
import io
import torch
from board_specialist import BoardNet,VERSION,SYMS,IID,LABELS,encode,pack
from pure_controls import BOARD_ITEMS


def export_expert(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if (ck['version'],ck['symbols'],ck['items'])!=(VERSION,SYMS,list(IID)):
        raise ValueError('Board specialist vocabulary or version mismatch')
    buf=io.BytesIO()
    torch.save({k:ck[k] for k in ('version','symbols','items','model','step','source')},buf)
    raw=buf.getvalue()
    return dict(version=VERSION,step=ck['step'],sha256=hashlib.sha256(raw).hexdigest()),raw


@lru_cache(maxsize=2)
def _load(raw,digest,step):
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('Board weights mismatch')
    ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    if (ck['version'],ck['symbols'],ck['items'],ck['step'])!=(VERSION,SYMS,list(IID),step):
        raise ValueError('Wrong board specialist')
    with torch.random.fork_rng(devices=[]):
        net=BoardNet().requires_grad_(False).eval()
        net.load_state_dict(ck['model'],strict=True)
    return net


def controller(config):
    spec=config['board_specialist']
    if config['model'].get('board_controller')!=VERSION or spec['version']!=VERSION:
        raise ValueError('Missing board controller or incompatible version')
    return _load(config['_board_weights'],spec['sha256'],spec['step'])


@torch.inference_mode()
def propose(net,obs):
    """Best non-skip action and predicted net coin delta on the current board."""
    state=encode(obs)
    column=state[-1]<2
    inputs=tuple(torch.as_tensor(value).unsqueeze(0) for value in state)
    gain,idx=net(inputs,only='column' if column else 'swap')[0].max(0)
    label=LABELS[idx.item()+(1 if column else 6)]
    if label not in obs['actions']:raise RuntimeError('Illegal specialist move')
    return label,gain.item()


def choose(net,obs):
    move,gain=propose(net,obs)
    return move if gain>0 else 'board_skip'


def public_config(config):
    return {k:v for k,v in config.items() if k!='_board_weights'}


def bind(config,saved):
    if config.get('board_specialist')!=saved.get('board_specialist'):
        raise ValueError('Board specialist changed. Migrate explicitly.')
    if config.get('board_specialist'):
        config=dict(config,_board_weights=saved['_board_weights'])
        controller(config)
    return config


def migrate(blob,specialist):
    """Preserve AdamW moments by parameter name, dropping only the old board gate."""
    from training_model import StateEncoder,PolicyValueNet
    spec,raw=export_expert(specialist)
    old=blob['config']
    if old.get('board_specialist') or 'board_gate_prior' not in old['model']:
        raise ValueError('Requires a legacy board-gated PPO model')
    previous=PolicyValueNet(StateEncoder(),old['model'])
    previous.load_state_dict(blob['model'])
    model_cfg=dict(old['model'],board_controller=VERSION)
    del model_cfg['board_gate_prior']
    cfg=dict(old,model=model_cfg,board_operation_training=False,board_specialist=spec,_board_weights=raw)
    controller(cfg)
    model=PolicyValueNet(StateEncoder(),model_cfg)
    removed={'board_gate.weight','board_gate.bias'}
    weights={k:v for k,v in blob['model'].items() if k not in removed}
    model.load_state_dict(weights,strict=True)
    old_names=list(dict(previous.named_parameters()))
    new_names=list(dict(model.named_parameters()))
    if set(old_names)-set(new_names)!=removed:raise ValueError('Unexpected architecture migration')
    opt=blob['optimizer']
    group,=opt['param_groups']
    index=dict(zip(old_names,group['params'],strict=True))
    state={i:opt['state'][index[k]] for i,k in enumerate(new_names) if index[k] in opt['state']}
    for i,p in enumerate(model.parameters()):
        if i in state and any(state[i][key].shape!=p.shape for key in ('exp_avg','exp_avg_sq')):
            raise ValueError('Incompatible optimizer moments')
    migrated=dict(state=state,param_groups=[dict(group,params=list(range(len(new_names))))])
    torch.optim.AdamW(model.parameters()).load_state_dict(migrated)
    return dict(blob,config=cfg,model=weights,optimizer=migrated)


if __name__=='__main__':
    from pathlib import Path
    import argparse,json
    p=argparse.ArgumentParser()
    for key in ('checkpoint','specialist','output','config'):p.add_argument(key,type=Path)
    a=p.parse_args()
    b=migrate(torch.load(a.checkpoint,map_location='cpu',weights_only=True),a.specialist)
    torch.save(b,a.output)
    cfg=public_config(b['config'])
    a.config.write_text(json.dumps(cfg,indent=2,ensure_ascii=False),encoding='utf8')
    print(b['update'],b['optimizer_steps_total'],cfg['board_specialist'])

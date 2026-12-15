"""Verify the five-rate map and AdamW checkpoint continuity on a real snapshot."""
from pathlib import Path
import math
import sys
import torch
from train import load_config,return_settings
from training_model import PolicyValueNet,StateEncoder
from layer_rates import checkpoint_optimizer,split_rates


def check(path):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    configs=Path(__file__).parent/'configs'
    cfg=load_config(configs/'ppo_f20_stable_slope.json')
    remote=load_config(configs/'ppo_f20_stable_remote.json')
    assert return_settings(remote)==return_settings(cfg)==(.1,.997)
    assert remote['gae_lambda']==cfg['gae_lambda']==.99
    assert (remote['num_envs'],remote['rollout_steps'])==(64,256)
    assert remote['updates']==20000 and remote['eval_every']==50 and 'eval_updates' not in remote
    assert remote['layer_lr_scales']==cfg['layer_lr_scales']
    assert remote['learning_rate']==remote['final_learning_rate']==cfg['learning_rate']
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=PolicyValueNet(StateEncoder(),cfg['model'])
    model.load_state_dict(ck['model'])
    lr=cfg['learning_rate']
    original=ck['optimizer']
    assert len(original['param_groups'])==1
    expected={'input_first':4e-6,'second':5e-6,'base':6e-6,'added':18e-6,'heads':12e-6}
    def optimizer():
        opt=torch.optim.AdamW(model.parameters())
        opt.load_state_dict(original)
        return opt
    # A legacy snapshot can have a different base LR. Only that field changes
    # on migration. All state tensors and the parameter order must match exactly.
    migrated=dict(original,param_groups=[dict(original['param_groups'][0],lr=lr)])
    for conf in [load_config(configs/'ppo_f20_stable_u10200.json'),cfg,remote]:
        opt=optimizer()
        split_rates(model,opt,conf)
        assert len(opt.param_groups)==len(conf['layer_lr_scales'])
        torch.testing.assert_close(checkpoint_optimizer(model,opt,lr),migrated,atol=0,rtol=0)
    by_id={id(p):g for g in opt.param_groups for p in g['params']}
    assert set(id(p) for p in model.parameters())==set(by_id)
    for name,p in model.named_parameters():
        root=name.split('.',1)[0]
        if name.startswith('encoder.layers.'):
            key=['input_first','second','base','added','added'][int(name.split('.')[2])]
        elif root in ('content','kind','numeric','binding'):key='input_first'
        elif root in ('encoder','global_mix','action','cost','relation_projection','economic_projection'):key='base'
        else:key='heads'
        group=by_id[id(p)]
        assert group['rate_key']==key and math.isclose(group['lr'],expected[key]),name
        assert math.isclose(lr*group['rate_scale'],expected[key]),name
    for keys in ({'second':.4},{'input_first':.3},{'second':float('nan'),'input_first':.3}):
        try:
            split_rates(model,optimizer(),dict(layer_lr_scales=dict(base=.5,added=1.5,heads=1.,**keys)))
        except ValueError:pass
        else:raise AssertionError('Invalid rate map accepted')
    # Verify that the next CPU AdamW step matches after converting to a single
    # group and reloading, including parameters with identical shapes.
    for group in opt.param_groups:group.update(fused=False,foreach=False)
    for p in model.parameters():p.grad=torch.randn_like(p)
    opt.step()
    restored=PolicyValueNet(StateEncoder(),cfg['model'])
    restored.load_state_dict(model.state_dict())
    other=torch.optim.AdamW(restored.parameters())
    from copy import deepcopy
    other.load_state_dict(deepcopy(checkpoint_optimizer(model,opt,lr)))
    split_rates(restored,other,cfg)
    for p,q in zip(model.parameters(),restored.parameters(),strict=True):
        p.grad=torch.randn_like(p);q.grad=p.grad.clone()
    opt.step();other.step()
    torch.testing.assert_close(model.state_dict(),restored.state_dict(),rtol=0,atol=0)
    left,right=opt.state_dict(),other.state_dict()
    assert left['param_groups']==right['param_groups']
    torch.testing.assert_close(left['state'],right['state'],rtol=0,atol=0)
    print('AdamW round-trip and five rates verified at',ck['update'],
          {g['rate_key']:(len(g['params']),g['lr']) for g in other.param_groups})


if __name__=='__main__':check(sys.argv[1])

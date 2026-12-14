"""Split AdamW after resume; serialize moments in original model order for legacy readers."""
import math

def split_rates(model, optimizer, config):
    scales=config.get('layer_lr_scales')
    if scales is None:return
    if set(scales)!={'base','added','heads'} or any(not math.isfinite(v) or v<=0 for v in scales.values()):
        raise ValueError('Expected positive base, added and heads scales')
    if len(model.encoder.layers)!=5 or len(optimizer.param_groups)!=1:
        raise ValueError('Expected depth-five model and canonical AdamW state')
    old=optimizer.param_groups[0]
    if list(map(id,old['params']))!=list(map(id,model.parameters())):
        raise ValueError('Unexpected optimizer parameter order')
    groups={k:[] for k in ('base','added','heads')}
    for name,p in model.named_parameters():
        if name.startswith(('encoder.layers.3.','encoder.layers.4.')):key='added'
        elif name.split('.')[0] in ('policy','values','rent_aux','income_aux','survival_aux','item_operation_policy','toggle_gate','board_gate','timing','timing_prior','timing_context','removal_timing','budget_state','budget_action','action_rent','symbol_gate'):key='heads'
        else:key='base'
        groups[key].append(p)
    if not all(groups.values()):raise ValueError('Incomplete learning rate groups')
    optimizer.param_groups[:]=[dict(old,params=params,rate_key=k,rate_scale=scales[k]) for k,params in groups.items()]

def checkpoint_optimizer(model, optimizer, lr):
    raw=optimizer.state_dict()
    if len(raw['param_groups'])==1:return raw
    order={id(p):i for i,p in enumerate(model.parameters())}
    remap={k:order[id(p)] for group,packed in zip(optimizer.param_groups,raw['param_groups'],strict=True)
           for p,k in zip(group['params'],packed['params'],strict=True)}
    if len(remap)!=len(order):raise ValueError('Incomplete optimizer state')
    single=dict(raw['param_groups'][0],params=list(range(len(order))),lr=lr)
    single.pop('rate_key');single.pop('rate_scale')
    return dict(state={remap[k]:v for k,v in raw['state'].items()},param_groups=[single])

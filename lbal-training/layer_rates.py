"""Split AdamW after resume; serialize moments in original model order for legacy readers."""
import math

LEGACY_KEYS=('base','added','heads')
SLOPE_KEYS=('input_first','second',*LEGACY_KEYS)

def split_rates(model, optimizer, config):
    scales=config.get('layer_lr_scales')
    if scales is None:return
    keys=SLOPE_KEYS if 'input_first' in scales else LEGACY_KEYS
    if set(scales)!=set(keys) or any(not math.isfinite(v) or v<=0 for v in scales.values()):
        raise ValueError('Expected positive base, added and heads scales with optional input_first and second')
    if len(model.encoder.layers)!=5 or len(optimizer.param_groups)!=1:
        raise ValueError('Expected depth-five model and canonical AdamW state')
    old=optimizer.param_groups[0]
    if list(map(id,old['params']))!=list(map(id,model.parameters())):
        raise ValueError('Unexpected optimizer parameter order')
    groups={k:[] for k in keys}
    for name,p in model.named_parameters():
        if 'input_first' in groups and name.startswith(('content.','kind.','numeric.','binding.','encoder.layers.0.')):key='input_first'
        elif 'second' in groups and name.startswith('encoder.layers.1.'):key='second'
        elif name.startswith(('encoder.layers.3.','encoder.layers.4.')):key='added'
        elif name.split('.')[0] in ('policy','values','rent_aux','income_aux','survival_aux','item_operation_policy','toggle_gate','board_gate','timing','timing_prior','timing_context','removal_timing','budget_state','budget_action','action_rent','symbol_gate'):key='heads'
        else:key='base'
        groups[key].append(p)
    if not all(groups.values()):raise ValueError('Incomplete learning rate groups')
    lr=config.get('learning_rate',old['lr'])
    optimizer.param_groups[:]=[dict(old,params=params,rate_key=k,rate_scale=scales[k],lr=lr*scales[k])
                               for k,params in groups.items()]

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

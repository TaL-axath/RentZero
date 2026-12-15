"""Random PPO optimizer batches. Only the internal computation sees state length."""
import numpy as np
import torch
from item_control_training import auxiliary_losses,item_control_entropy


def behavior_kl(old,new,legal):
    """Forward KL with a frozen behavior distribution, differentiable in new."""
    old=old.detach()[:,:new.shape[1]].float()
    delta=(old-new.float()).masked_fill(~legal,0.)
    return (old.exp()*delta).sum(1).clamp_min(0.)


@torch.no_grad()
def action_kl(old,new,legal):
    """Guard-only callers need no gradient graph."""
    return behavior_kl(old,new,legal)


def split_for_memory(ids,lengths,budget):
    """Minimize padded tokens for two pieces, using more if required by the cap."""
    sizes=lengths[ids]
    if int(sizes.max())*len(ids)<=budget:return (ids,)
    order=np.argsort(sizes,kind='stable')
    ids=ids[order];sizes=sizes[order]
    parts=[]
    # Single oversized states must remain intact, as in the original sampler.
    while len(ids):
        if int(sizes[-1])*len(ids)<=budget:
            parts.append(ids)
            break
        cut=np.arange(1,len(ids))
        left=sizes[:-1]*cut
        right=sizes[-1]*(len(ids)-cut)
        possible=(left<=budget)&(right<=budget)
        if possible.any():
            j=int(cut[np.where(possible,left+right,np.iinfo(np.int64).max).argmin()])
            parts.extend((ids[:j],ids[j:]))
            break
        take=max(1,budget//int(sizes[-1]))
        parts.append(ids[-take:])
        ids=ids[:-take];sizes=sizes[:-take]
    return tuple(parts)


def logical_batches(lengths,size,budget,rng,*,packed_padded_limit=None):
    if min(size,budget)<1:raise ValueError('Expected positive batch size and token budget')
    lengths=np.asarray(lengths,dtype=np.int64)
    if not len(lengths):return
    if lengths.min()<1:raise ValueError('Empty state')
    # Balance incomplete epochs too. A standard 16384 rollout yields exactly 64 groups.
    for ids in np.array_split(rng.permutation(len(lengths)),(len(lengths)+size-1)//size):
        # In packed mode the encoder only sees live tokens. Cap padded storage
        # separately for the input embedding and downstream policy heads.
        if (packed_padded_limit is not None and lengths[ids].sum()<=budget
                and len(ids)*lengths[ids].max()<=packed_padded_limit):
            yield (ids,)
        else:
            yield split_for_memory(ids,lengths,budget)


def normalizers(targets,parts):
    ids=np.concatenate(parts)
    labels=['rent','income','survival']
    if 'action_rent_mask' in targets:labels.append('action_rent')
    return tuple(max(1,int(targets[k+'_mask'][ids].sum())) for k in labels)


def backward_piece(model,b,y,config,taus,weight,denoms,dtype,compact,scale):
    forecast=bool(config['model'].get('action_rent')) if 'model' in config else False
    extra={'predict_rent':True} if forecast else {}
    out=model(b,encoder_dtype=dtype,compact_attributes=compact,**extra)
    distribution=torch.distributions.Categorical(logits=out['logits'],validate_args=False)
    log_ratio=distribution.log_prob(y['actions'])-y['logps']
    ratio=log_ratio.exp()
    beta=config.get('behavior_kl_coefficient',0.)
    if beta:
        kl=behavior_kl(y['old_policy'],distribution.logits,b['action_mask']).mean()
    elif config.get('exact_action_kl',False):
        kl=action_kl(y['old_policy'],distribution.logits,b['action_mask']).mean()
    else:kl=((ratio-1)-log_ratio).mean()
    adv=y['advantages'];clip=config['clip_ratio']
    policy=-torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv).mean()
    value=torch.nn.functional.mse_loss(out['values'],y['returns'])
    # Auxiliaries use the whole group's valid label counts, not the piece size.
    rent,income,survival=auxiliary_losses(out,y,taus,denoms)
    h=distribution.entropy()
    if config.get('item_control_entropy',False):
        bonus=item_control_entropy(out['logits'],b['action_kinds'],b['action_mask'],model.toggle_kind,y['entropy_coefficient'],
            config.get('toggle_gate_entropy_coefficient',.0001),config.get('toggle_conditional_entropy_coefficient',.002),
            model.board_kinds if model.board_gate is not None else (),distribution=distribution,sample_entropy=h)
    else:bonus=(y['entropy_coefficient']*h).mean()
    if getattr(model,'symbol_gate',None) is not None:
        bonus=bonus+model.symbol_gate.entropy_correction(out['logits'],distribution.probs,b,y['entropy_coefficient'])
    head=getattr(model,'removal_timing',None)
    if head is not None:
        from removal_policy import timing_entropy_correction
        bonus=bonus+timing_entropy_correction(out['logits'],distribution.probs,b,head,
            y['entropy_coefficient'],config['removal_gate_entropy_coefficient'])
    loss=weight*(policy+config['value_coefficient']*value-bonus)+config['rent_aux_coefficient']*rent+config['income_aux_coefficient']*income+config.get('survival_aux_coefficient',0.)*survival
    if beta:
        loss=loss+weight*beta*kl
    if forecast:
        mask=y['action_rent_mask']
        den=denoms[3] if denoms is not None else mask.sum().clamp_min(1)
        chosen=out['action_rent'].gather(1,y['actions'][:,None]).squeeze(1)
        scores=torch.nn.functional.binary_cross_entropy_with_logits(chosen,y['rent'],reduction='none')
        action_loss=(scores*mask).sum()/den
        loss=loss+config['action_rent_coefficient']*action_loss
    (loss*scale).backward()
    with torch.no_grad():
        clipped=((ratio-1).abs()>clip).float().mean()
        metrics=[weight*policy,weight*value,rent,income,survival,weight*h.mean(),weight*kl,weight*clipped]
        if forecast:
            metrics.extend([action_loss,*[((pred.sigmoid()-y['rent']).square()*mask).sum()/den
                                         for pred in (chosen,out['rent'])]])
        return torch.stack((*metrics,loss))


def optimize_group(model,optimizer,parts,fetch,targets,config,taus,amp_dtype,compact,preference=None,step=0):
    """Return metrics (None if rejected), KL, and retry count. No partial update."""
    n=sum(map(len,parts))
    denoms=normalizers(targets,parts) if len(parts)>1 else None
    for retry,dtype in enumerate((amp_dtype,None) if amp_dtype is not None else (None,)):
        optimizer.zero_grad(set_to_none=True)
        scale=128. if dtype==torch.float16 else 1.
        metrics=None
        for index in parts:
            b,y=fetch(index)
            row=backward_piece(model,b,y,config,taus,len(index)/n,denoms,dtype,compact,scale)
            metrics=row if metrics is None else metrics+row
            del b,y
        if preference is not None:
            pref=preference.loss(model,step)
            (pref*scale).backward()
            metrics[-1]+=pref.detach()
        if scale!=1.:torch._foreach_mul_([p.grad for p in model.parameters() if p.grad is not None],1./scale)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['max_grad_norm'])
        # A single device readback for both the overflow and whole-batch KL guards.
        ok,kl=torch.stack((torch.isfinite(metrics).all() & torch.isfinite(norm),metrics[6])).tolist()
        if not ok:
            optimizer.zero_grad(set_to_none=True)
            if dtype is None:raise FloatingPointError('Non-finite logical PPO update')
            continue
        if kl>config['target_kl']*config['kl_stop_multiplier']:
            optimizer.zero_grad(set_to_none=True)
            return None,kl,retry
        optimizer.step()
        metrics[-1]=norm.detach()
        if preference is not None:metrics=torch.cat((metrics,pref.detach().reshape(1)))
        return metrics,kl,retry


def fused_adam(opt):
    for g in opt.param_groups:
        g['fused']=True;g['foreach']=False
        for p in g['params']:
            state=opt.state.get(p)
            if state and 'step' in state:state['step']=state['step'].to(p.device)

"""Append survival heads without changing existing policy/critic parameters."""
import copy
import torch
from training_model import StateEncoder,PolicyValueNet


def migrate_blob(source):
    if source['config']['model'].get('survival_aux'):raise ValueError('Already migrated')
    encoder=StateEncoder()
    if source['schema_sha256']!=encoder.fingerprint:raise ValueError('Schema mismatch')
    blob=copy.deepcopy(source)
    old=PolicyValueNet(encoder,source['config']['model'])
    old.load_state_dict(source['model'],strict=True)
    blob['config']['model']['survival_aux']=True
    model=PolicyValueNet(encoder,blob['config']['model'])
    state=model.state_dict()
    state.update({k:v.clone() for k,v in source['model'].items()})
    model.load_state_dict(state,strict=True)
    old_names=list(dict(old.named_parameters()));new_names=list(dict(model.named_parameters()))
    assert new_names[:len(old_names)]==old_names
    extra=new_names[len(old_names):]
    assert len(extra)==4 and all(x.startswith('survival_aux.') for x in extra)
    opt=blob['optimizer'];assert len(opt['param_groups'])==1
    ids=opt['param_groups'][0]['params'];assert len(ids)==len(old_names)
    first=max(ids)+1;ids.extend(range(first,first+len(extra)))
    optimizer=torch.optim.AdamW(model.parameters());optimizer.load_state_dict(opt)
    blob['model']=state;blob['best_score']=-1.
    blob['survival_migration']=dict(source_update=source['update'],heads=['next_rent','second_rent','terminal_win'])
    return blob

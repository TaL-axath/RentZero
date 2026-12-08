"""Append a zero economic adapter, preserving all trained weights/Adam moments."""
from pathlib import Path
import argparse,copy,json
import torch
from training_model import StateEncoder,PolicyValueNet
from candidate_economics import FIELDS,FINGERPRINT,SCHEMA

def migrate(source,target):
    blob=torch.load(source,map_location='cpu',weights_only=True);e=StateEncoder()
    if blob['schema_sha256']!=e.fingerprint or blob['config']['model'].get('economic_dim'):raise ValueError('Incompatible or already migrated checkpoint')
    old=PolicyValueNet(e,blob['config']['model']);old.load_state_dict(blob['model'])
    c=copy.deepcopy(blob['config']);c['model'].update(economic_dim=len(FIELDS),economic_sha256=FINGERPRINT)
    new=PolicyValueNet(e,c['model']);result=new.load_state_dict(blob['model'],strict=False)
    assert result.missing_keys==['economic_projection.weight','economic_projection.bias'] and not result.unexpected_keys
    old_names=list(dict(old.named_parameters()));new_names=list(dict(new.named_parameters()));assert new_names[:len(old_names)]==old_names
    opt=copy.deepcopy(blob['optimizer']);assert len(opt['param_groups'])==1
    ids=opt['param_groups'][0]['params'];assert ids==list(range(len(old_names)));ids.extend(range(len(old_names),len(new_names)))
    optimizer=torch.optim.AdamW(new.parameters());optimizer.load_state_dict(opt)
    for key,value in blob['model'].items():assert torch.equal(value,new.state_dict()[key])
    blob.update(model=new.state_dict(),optimizer=opt,config=c,economic_schema=SCHEMA,economic_migration=dict(source=str(Path(source).resolve()),source_update=blob['update']))
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True);torch.save(blob,target)
    return blob

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('target');a=p.parse_args();b=migrate(a.source,a.target);print(json.dumps(dict(update=b['update'],economic_dim=len(FIELDS),parameters=sum(v.numel() for v in b['model'].values()))))

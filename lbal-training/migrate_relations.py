"""Explicit zero-adapter migration; preserve old weights and AdamW moments."""
from pathlib import Path
import argparse,copy,json
import torch
from training_model import StateEncoder,PolicyValueNet
from pure_relations import FEATURES,FINGERPRINT,SCHEMA,audit

def migrate(source,target,config=None):
    blob=torch.load(source,map_location='cpu',weights_only=True);encoder=StateEncoder()
    if blob['schema_sha256']!=encoder.fingerprint:raise ValueError('Entity schema mismatch')
    if blob['config']['model'].get('relation_dim'):raise ValueError('Already migrated')
    config=copy.deepcopy(config or blob['config']);config['model']=dict(config['model'],relation_dim=len(FEATURES),relation_sha256=FINGERPRINT)
    old=PolicyValueNet(encoder,blob['config']['model']);old.load_state_dict(blob['model'])
    new=PolicyValueNet(encoder,config['model']);missing=new.load_state_dict(blob['model'],strict=False)
    assert missing.missing_keys==['relation_projection.weight','relation_projection.bias'] and not missing.unexpected_keys
    old_names=list(dict(old.named_parameters()));new_names=list(dict(new.named_parameters()))
    assert new_names[:len(old_names)]==old_names
    opt=copy.deepcopy(blob['optimizer']);assert len(opt['param_groups'])==1
    ids=opt['param_groups'][0]['params'];assert ids==list(range(len(old_names)))
    ids.extend(range(len(old_names),len(new_names)))
    optimizer=torch.optim.AdamW(new.parameters());optimizer.load_state_dict(opt)
    for k,v in blob['model'].items():assert torch.equal(v,new.state_dict()[k])
    blob.update(model=new.state_dict(),optimizer=optimizer.state_dict(),config=config,relation_schema=SCHEMA,
                migration=dict(source=str(Path(source).resolve()),source_update=blob['update'],kind='zero_relation_projection_preserve_adamw'))
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True);torch.save(blob,target)
    return blob

def main():
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('target');p.add_argument('--config');args=p.parse_args()
    config=json.loads(Path(args.config).read_text()) if args.config else None
    blob=migrate(args.source,args.target,config)
    print(json.dumps(dict(update=blob['update'],parameters=sum(v.numel() for v in blob['model'].values()),relation_dim=len(FEATURES))))

if __name__=='__main__':main()

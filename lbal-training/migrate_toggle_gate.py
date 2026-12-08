"""Add a trainable, count-independent item-toggle gate to an existing v2 model."""
import argparse,copy,json
from pathlib import Path
import torch
from training_model import StateEncoder,PolicyValueNet


def migrate_blob(source,prior=.001):
    e=StateEncoder()
    if source['schema_sha256']!=e.fingerprint:raise ValueError('Expected current v2 encoder schema')
    if 'toggle_gate_prior' in source['config']['model']:raise ValueError('Already gated')
    blob=copy.deepcopy(source)
    old=PolicyValueNet(e,source['config']['model'])
    old.load_state_dict(source['model'],strict=True)
    blob['config']['model']['toggle_gate_prior']=prior
    model=PolicyValueNet(e,blob['config']['model'])
    state=model.state_dict()
    for key,value in source['model'].items():state[key]=value.clone()
    model.load_state_dict(state,strict=True)
    old_names=list(dict(old.named_parameters()));new_names=list(dict(model.named_parameters()))
    assert new_names[:len(old_names)]==old_names
    assert new_names[len(old_names):]==['toggle_gate.weight','toggle_gate.bias']
    opt=blob['optimizer'];assert len(opt['param_groups'])==1
    ids=opt['param_groups'][0]['params'];assert len(ids)==len(old_names)
    next_id=max(ids)+1
    ids.extend(range(next_id,next_id+2))  # Adam initializes only the new states lazily.
    optimizer=torch.optim.AdamW(model.parameters());optimizer.load_state_dict(opt)
    blob['model']=state;blob['best_score']=-1.
    blob['toggle_gate_migration']=dict(source_update=source['update'],prior=prior,
                                     semantics='learned_total_toggle_probability')
    return blob


def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('target',type=Path)
    args=p.parse_args()
    if args.target.exists():raise ValueError('Refusing to overwrite existing weights')
    blob=migrate_blob(torch.load(args.source,map_location='cpu',weights_only=True))
    args.target.parent.mkdir(parents=True,exist_ok=True);torch.save(blob,args.target)
    print(json.dumps(dict(update=blob['update'],target=str(args.target))))


if __name__=='__main__':main()

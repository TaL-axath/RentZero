"""Explicit v1 -> v2 item-control migration; preserve weights and Adam history.

New embedding rows are initialized; old rows and every unchanged tensor remain
bit exact. Optimizer moments for added rows start at zero. Old environment
state pools cannot be reused after the rules change and are disabled in config.
"""
import argparse,copy,hashlib,json
from pathlib import Path
import torch
from training_model import StateEncoder,PolicyValueNet

def migrate_blob(source):
    old_schema=json.loads((Path(__file__).resolve().parents[1]/'lbal-env/encoding-schema-v1.json').read_text())
    fingerprint=hashlib.sha256(json.dumps(old_schema,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if source['schema_sha256']!=fingerprint:raise ValueError('Expected exact v1 schema')
    e=StateEncoder();blob=copy.deepcopy(source)
    for key in ('vocabulary','token_kinds','action_kinds'):
        assert e.schema[key][:len(old_schema[key])]==old_schema[key]
    model=PolicyValueNet(e,blob['config']['model']);state=model.state_dict()
    grow={'content.weight','kind.weight','action.weight'}
    for name,old in blob['model'].items():
        new=state[name]
        if name in grow:
            assert new.shape[1:]==old.shape[1:] and new.shape[0]>=old.shape[0]
            new[:len(old)].copy_(old)
        else:
            assert new.shape==old.shape,(name,new.shape,old.shape)
            new.copy_(old)
    model.load_state_dict(state,strict=True)
    opt=blob['optimizer'];names=list(dict(model.named_parameters()))
    assert len(opt['param_groups'])==1,'Unsupported optimizer grouping'
    ids=opt['param_groups'][0]['params'];assert len(ids)==len(names)
    for pid,name in zip(ids,names):
        if name not in grow:continue
        for key,value in list(opt['state'].get(pid,{}).items()):
            if torch.is_tensor(value) and value.shape==blob['model'][name].shape:
                expanded=value.new_zeros(state[name].shape);expanded[:len(value)]=value
                opt['state'][pid][key]=expanded
    check=torch.optim.AdamW(model.parameters());check.load_state_dict(opt)
    blob['model']=state;blob['schema_sha256']=e.fingerprint
    old_pool=blob['config'].pop('state_curriculum',None)
    blob['config']['state_curriculum']=None
    blob['config']['canonical_item_toggles']=True
    # Previous best_score was measured under different legal actions/rules.
    blob['best_score']=-1.
    blob['controls_migration']=dict(source_update=source['update'],source_schema=fingerprint,disabled_state_curriculum=old_pool,requires_new_evaluation=True)
    return blob

def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('target',type=Path);a=p.parse_args()
    if a.source.resolve()==a.target.resolve() or a.target.exists():raise ValueError('Use a new checkpoint path')
    result=migrate_blob(torch.load(a.source,map_location='cpu',weights_only=True))
    a.target.parent.mkdir(parents=True,exist_ok=True);torch.save(result,a.target)
    a.target.with_suffix('.config.json').write_text(json.dumps(result['config'],indent=2)+'\n')
    print(json.dumps(dict(update=result['update'],schema=result['schema_sha256'],target=str(a.target))))

if __name__=='__main__':main()

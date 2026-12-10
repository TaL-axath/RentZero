"""Preserve trained policy and Adam state; conservatively reopen useful toggles."""
import argparse,copy,json,math
from pathlib import Path
import torch
from training_model import StateEncoder,PolicyValueNet
from pure_item_scope import SCOPE_VERSION


def migrate(source,prior=0.001):
    blob=copy.deepcopy(source)
    if 'toggle_gate.bias' not in blob['model']:raise ValueError('Source needs existing toggle gate')
    if blob['config']['model'].get('item_control_scope'):raise ValueError('Already migrated')
    blob['config']['model']['item_control_scope']=SCOPE_VERSION
    blob['config']['model']['toggle_gate_prior']=prior
    blob['config'].update(disable_item_toggles=False,canonical_item_toggles=True,item_control_entropy=True,
                          toggle_gate_entropy_coefficient=0.0001,toggle_conditional_entropy_coefficient=0.002)
    blob['model']['toggle_gate.weight'].zero_()
    blob['model']['toggle_gate.bias'].fill_(math.log(prior/(1-prior)))
    model=PolicyValueNet(StateEncoder(),blob['config']['model'])
    model.load_state_dict(blob['model'],strict=True)
    names=list(dict(model.named_parameters()));ids=blob['optimizer']['param_groups'][0]['params']
    if len(names)!=len(ids):raise ValueError('Unexpected optimizer layout')
    for name,number in zip(names,ids):
        if name.startswith('toggle_gate.'):blob['optimizer']['state'].pop(number,None)
    blob['best_score']=-1.0  # This scope needs its own evaluation baseline.
    blob['item_control_migration']=dict(source_update=source['update'],source_best_score=source['best_score'],
        toggle_prior=prior,scope=SCOPE_VERSION,ordinary_weights_preserved=True)
    return blob


def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('target',type=Path);a=p.parse_args()
    if a.target.exists():raise ValueError('Target already exists')
    blob=migrate(torch.load(a.source,map_location='cpu',weights_only=True))
    a.target.parent.mkdir(parents=True,exist_ok=True);torch.save(blob,a.target)
    print(json.dumps(blob['item_control_migration']))

if __name__=='__main__':main()

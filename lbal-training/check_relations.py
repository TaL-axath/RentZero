"""Semantic regressions, full content encoding, model migration and PPO smoke."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lbal-env'))
import copy,json,pickle
import numpy as np
import torch
from pure_env import PureDecisionEnv
from pure_logic import Symbol,BASE
from pure_items import Item,SUPPORTED
from candidate_relations import candidate_features,INDEX,FEATURES,FINGERPRINT,AUDIT,RAW
from training_model import StateEncoder,PolicyValueNet,tensor_batch
from training_workers import compact,pack_rows,unpack_rows

def decoded(obs,label):
    a,m=candidate_features(obs);row=a[obs['actions'].index(label)];mask=m[obs['actions'].index(label)]
    return {k:(float(row[i]) if k in RAW else float(np.sign(row[i])*np.expm1(abs(row[i])))) for k,i in INDEX.items() if mask[i]}

def environment(types,items=()):
    env=PureDecisionEnv();env.reset(seed=42,floor=20,unlocked=True);env.offer=None;env.run.phase='spin'
    env.run.inventory=[Symbol.parse(t) for t in types];env.run.items=[Item.parse(t) for t in items];env.run.resources.update(removals=10,rerolls=10)
    return env

def main():
    checks=[]
    for t in ('oyster','sand_dollar','jellyfish','pufferfish','cat'):
        env=environment([t]+['coin']*20,[Item('gray_pepper'),Item('brown_pepper'),Item('gray_pepper_essence')]);obs=env.observe();before=copy.deepcopy(obs)
        d=decoded(obs,'remove:0');after,*_=env.step('remove:0',revision=obs['revision'])
        assert obs==before
        for key,actual in [('inventory_delta',len(after['symbols'])-len(obs['symbols'])),('immediate_coins',after['coins']-obs['coins'])]:assert abs(d[key]-actual)<1e-4,(t,key,d,actual)
        for k in ('rerolls','removals','essences'):
            key={'rerolls':'reroll_delta','removals':'removal_delta','essences':'essence_delta'}[k]
            assert abs(d[key]-(after['resources'][k]-obs['resources'][k]))<1e-4
    checks.append('Removal immediate cash/resources and oyster replacement agree with actual environment; no observation mutation')
    env=environment([dict(type='mrs_fruit',permanent_bonus=30),'mrs_fruit','cherry']);obs=env.observe()
    a,b=decoded(obs,'remove:0'),decoded(obs,'remove:1')
    assert abs(a['intrinsic_payout']-b['intrinsic_payout']-30)<1e-4 and abs(a['growth_targets']-1)<1e-5
    checks.append('Instance growth retained and growth food relation counted')
    env=environment(['dwarf','ore','bounty_hunter','farmer','bronze_arrow'],[Item('dwarven_anvil'),Item('zaroffs_contract'),Item('quiver')]);obs=env.observe()
    assert decoded(obs,'remove:0')['consume_targets']>=1 and decoded(obs,'remove:2')['consume_targets']>=2
    assert abs(decoded(obs,'remove:4')['item_partners']-1)<1e-5
    checks.append('Anvil, contract and quiver conditional relations')
    env=environment(['cat','milk']);env.run.boss.fine_print=[{'num':15,'dynamic_icon':'cat'}];obs=env.observe()
    assert decoded(obs,'remove:0')['consume_targets']==0 and decoded(obs,'remove:1')['consumers']==0
    checks.append('Fine print suppresses source effects')
    env=environment(['cat']*21);obs=env.observe();d=decoded(obs,'remove:0');assert abs(d['overflow_delta']+1)<1e-5 and d['empty_delta']==0
    checks.append('Inventory threshold and dilution')
    # Every supported symbol and item can be encoded as a candidate without fallback.
    env=environment(list(sorted(set(BASE)-{'empty'})));obs=env.observe()
    full=candidate_features(obs);assert np.isfinite(full[0]).all()
    for kind,pool in [('symbols',set(BASE)-{'empty'}),('items',SUPPORTED)]:
        o=copy.deepcopy(obs);o['decision_context']['offer_kind']=kind;o['cards']=[dict(slot=i,type=t) for i,t in enumerate(sorted(pool))];o['actions']=[f'pick:{i}' for i in range(len(pool))]
        v,m=candidate_features(o);assert v.shape==(len(pool),len(FEATURES)) and np.isfinite(v).all()
    checks.append('All supported symbols/items covered by explicit audit and finite feature encoding')
    encoder=StateEncoder();base=compact(encoder,obs);encoder.relation_features=True;enriched=compact(encoder,obs)
    restored=unpack_rows(pickle.loads(pickle.dumps(pack_rows([dict(state=enriched)]))))[0]['state']
    assert np.array_equal(restored['relations'],enriched['relations'])
    config=dict(width=32,heads=4,layers=1,ff_width=64);torch.set_num_threads(2)
    old=PolicyValueNet(encoder,config).eval();new=PolicyValueNet(encoder,dict(config,relation_dim=len(FEATURES),relation_sha256=FINGERPRINT)).eval()
    result=new.load_state_dict(old.state_dict(),strict=False);assert result.missing_keys==['relation_projection.weight','relation_projection.bias'] and not result.unexpected_keys
    b0=tensor_batch(encoder,[base],'cpu');b1=tensor_batch(encoder,[restored],'cpu')
    with torch.no_grad():assert torch.equal(old(b0)['logits'],new(b1)['logits'])
    out=new(b1);loss=-out['logits'][0].log_softmax(-1)[1];loss.backward()
    assert torch.isfinite(new.relation_projection.weight.grad).all() and new.relation_projection.weight.grad.abs().sum()>0
    old_names=list(dict(old.named_parameters()));new_names=list(dict(new.named_parameters()));assert new_names[:len(old_names)]==old_names
    checks.append('Packed IPC preserves features; zero adapter preserves logits; gradients finite/nonzero; old optimizer parameter order retained')
    print(json.dumps(dict(passed=len(checks),checks=checks,dimensions=len(FEATURES),symbols=len(AUDIT['symbols']),items=len(AUDIT['items'])),indent=2))

if __name__=='__main__':main()

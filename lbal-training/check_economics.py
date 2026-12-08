"""Economic semantics against actual deterministic engine settlements."""
from pathlib import Path
import sys,copy,json,pickle,math,random
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lbal-env'))
import numpy as np
import torch
from pure_env import PureDecisionEnv
from pure_logic import Symbol,settle,BASE
from pure_items import Item,SUPPORTED
from candidate_economics import Context,candidate_features,INDEX,FIELDS,FINGERPRINT,decompose,payout
from training_workers import compact,pack_rows,unpack_rows
from training_model import StateEncoder,PolicyValueNet,tensor_batch

def observation(symbols,items=(),fine_print=()):
    env=PureDecisionEnv();env.reset(seed=42,floor=20,unlocked=True);env.offer=None;env.run.phase='spin'
    env.run.inventory=[Symbol.parse(s) for s in symbols];env.run.items=[Item.parse(x) for x in items];env.run.resources['removals']=10;env.run.boss.fine_print=list(fine_print)
    return env.observe()

def pick(obs,t,kind='symbols'):
    o=copy.deepcopy(obs);o['decision_context']['offer_kind']=kind;o['cards']=[dict(slot=0,type=t,selectable=True)];o['actions']=['pick:0'];return o

def decoded(obs,label):
    v,m=candidate_features(obs);i=obs['actions'].index(label)
    return {k:float(np.sign(v[i,j])*np.expm1(abs(v[i,j]))) for k,j in INDEX.items() if m[i,j]}

def main():
    checks=[];scenarios=[
        (['dog','comedian','comedian'],[],[6,7,11],{}),
        (['flower','sun','rain'],[],[6,7,11],{}),
        ([Symbol('pearl',permanent_bonus=5,permanent_multiplier=3),'dame'],['cleaning_rag'],[6,7],{}),
        (['clubs','spades','hearts','joker'],['fifth_ace'],[6,7,11,12],{}),
        (['amethyst','dame','light_bulb'],['cleaning_rag'],[6,7,11],{}),
        (['pear','chef','farmer'],['fruit_basket'],[6,7,11],{}),
        (['dog','comedian'],[],[0,19],{}),
        (['flower','sun'],['clear_sky'],[0,19],{}),
        (['pearl','bronze_arrow','silver_arrow'],['quiver'],[6,5,1],{5:[3,7],1:[5,1]}),
        (['crab','crab','crab'],[],[5,7,12],{}),
    ]
    for raw,items,pos,directions in scenarios:
        symbols=[Symbol.parse(s) for s in raw];obs=observation(symbols,items)
        components=Context(obs,positions=pos,directions=directions).components(symbols)
        board=['empty']*20
        for i,s in zip(pos,symbols):board[i]=s
        result=settle(board,items=items,directions=directions,rng=random.Random(0))
        expected=[math.floor(payout(*c[:2])+.5) if c[0]>=0 else c[0] for c in components]
        actual=[result.payouts[i] for i in pos]
        assert expected==actual,(raw,expected,actual)
    checks.append('Ten deterministic board cases match engine payouts: stacking, static items, growth, suits, geometry and quiver arrows')
    # Conditional potentials on a tightly adjacent configuration match marginal engine behavior.
    base=observation(['dog','comedian']);one=decoded(pick(base,'comedian'),'pick:0')
    two=decoded(pick(observation(['dog','comedian','comedian']),'comedian'),'pick:0')
    assert two['others_multiply_delta']>one['others_multiply_delta']>0
    assert one['others_overlap_targets']>=1
    assert abs(two['others_multiply_delta']/one['others_multiply_delta']-3)<1e-5
    add=decoded(pick(observation([Symbol('pearl',permanent_multiplier=3)]),'cleaning_rag','items'),'pick:0')
    assert abs(add['others_add_delta']-3)<1e-5 and abs(add['others_multiply_delta'])<1e-6
    checks.append('Stackable multiplier marginal grows 3x; additive item gain scales with existing permanent multiplier')
    d=decompose((5,3),(7,6));assert d==(6,15,6,27)
    d=decompose((-2,3),(-2,9));assert d==(0,0,0,0)
    d=decompose((-2,3),(2,6));assert abs(sum(d[:3])-d[3])<1e-9
    checks.append('Add/multiply/cross decomposition is exact, including negative payouts and crossing zero')
    obs=observation(['dog','comedian','comedian']);rem=decoded(obs,'remove:2')
    assert abs(rem['others_total_delta']+one['others_total_delta'])<1e-4
    obs=observation([Symbol('dog',permanent_bonus=10),'dog','comedian']);assert decoded(obs,'remove:0')['self_current_value_sum']>decoded(obs,'remove:1')['self_current_value_sum']
    checks.append('Removal reverses multiplier contribution; identical types retain distinct permanent growth')
    suppressed=pick(observation(['dog','comedian'],fine_print=[dict(num=15,dynamic_icon='comedian')]),'comedian')
    assert decoded(suppressed,'pick:0')['others_total_delta']==0
    before=copy.deepcopy(suppressed);candidate_features(suppressed);assert before==suppressed
    unknown=decoded(pick(observation(['cat']),'quiver','items'),'pick:0');assert unknown['unmodeled_links']>0 and unknown['static_item_covered']==0
    checks.append('Fine-print suppression and explicit partial-coverage flags; observation remains immutable')
    obs=observation(list(sorted(set(BASE)-{'empty'})))
    for kind,pool in [('symbols',set(BASE)-{'empty'}),('items',SUPPORTED)]:
        o=copy.deepcopy(obs);o['decision_context']['offer_kind']=kind;o['cards']=[dict(slot=i,type=t,selectable=True) for i,t in enumerate(sorted(pool))];o['actions']=[f'pick:{i}' for i in range(len(pool))]
        v,m=candidate_features(o);assert np.isfinite(v).all() and v.shape==(len(pool),len(FIELDS))
    checks.append('All supported candidates produce finite values with explicit partial semantics')
    obs=observation(['dog','comedian','pearl','dame']);e=StateEncoder();e.relation_features=True;old_state=compact(e,obs);e.economic_features=True;new_state=compact(e,obs)
    restored=unpack_rows(pickle.loads(pickle.dumps(pack_rows([dict(state=new_state)]))))[0]['state'];assert np.array_equal(restored['economics'],new_state['economics'])
    from pure_relations import FEATURES as REL_FIELDS,FINGERPRINT as REL_HASH
    cfg=dict(width=32,layers=1,heads=4,ff_width=64,relation_dim=len(REL_FIELDS),relation_sha256=REL_HASH)
    torch.set_num_threads(2);old=PolicyValueNet(e,cfg).eval();new=PolicyValueNet(e,dict(cfg,economic_dim=len(FIELDS),economic_sha256=FINGERPRINT)).eval();new.load_state_dict(old.state_dict(),strict=False)
    with torch.no_grad():
        a=old(tensor_batch(e,[old_state],'cpu'));b=new(tensor_batch(e,[restored],'cpu'));assert all(torch.equal(a[k],b[k]) for k in a)
    y=new(tensor_batch(e,[restored],'cpu'));(-y['logits'].log_softmax(-1)[0,1]).backward();assert new.economic_projection.weight.grad.abs().sum()>0
    assert list(dict(new.named_parameters()))[:len(list(old.parameters()))]==list(dict(old.named_parameters()))
    checks.append('Zero adapter preserves all outputs exactly; economic gradients nonzero; IPC and parameter ordering preserved')
    print(json.dumps(dict(passed=len(checks),checks=checks,dimensions=len(FIELDS),fingerprint=FINGERPRINT),indent=2))

if __name__=='__main__':main()

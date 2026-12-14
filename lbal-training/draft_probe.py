"""Counterfactual F20 same-rarity N-way draft probe. No changes to the training environment."""
from pathlib import Path
from argparse import ArgumentParser
import json, hashlib, math, collections
import torch
from training_workers import Actor,compact
from training_model import PolicyValueNet, StateEncoder, tensor_batch
from pure_items import CATALOG, DATA
from pure_draft import RARITIES
from pure_encoding import FIELDS

def json_read(p):
    return p and json.loads(p.read_text(encoding="utf8"))

def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('checkpoint',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--names',type=Path)
    ap.add_argument('--items',type=Path)
    ap.add_argument('--opening',type=Path,help='Optional matched first-pick results for common symbols')
    args=ap.parse_args()
    torch.set_num_threads(2)
    enc=StateEncoder()
    digest=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    b=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    cfg=dict(b['config'],state_curriculum=None,no_mining=None,native_hotspots=False)
    assert enc.fingerprint==b['schema_sha256']
    model=PolicyValueNet(enc,cfg['model']).eval()
    model.load_state_dict(b['model'])
    actor=Actor(900200000,cfg)
    start=actor.reset(dict(floors=[20],weights=[1]))
    env=actor.env
    assert actor.obs['phase']=='choose_symbol' and not actor.obs['items'] and actor.obs['rent_paid']==0
    assert not env.pending and not actor.obs['resources']['rerolls']
    names=json_read(args.names) or {}
    item_names=json_read(args.items) or {}
    baseline={}
    if args.opening:
        d=json_read(args.opening)
        assert d['models'][str(b['update'])]==digest
        index=list(d['models']).index(str(b['update']))
        for x in d['records']:
            for k in set(x['cards']):
                stats=baseline.setdefault(k,[0,0])
                stats[0]+=x['p'][index]==k
                stats[1]+=1
    summary=dict(update=b['update'],sha256=digest,start=start['summary'],inventory=[s['type'] for s in actor.obs['symbols']],
                 opening_n=len(d['records']) if args.opening else 0,panels=[])
    def make_state(kind,rarity,cards):
        symbol=kind=='symbols'
        env.run.phase='choose_symbol' if symbol else 'choose_item'
        constraint=dict(forced_rarity=[],or_better=True,_source='normal') if symbol else dict(forced_rarity=(['essence']*3 if rarity=='essence' else []))
        env.offer=dict(kind=kind,cards=cards,constraint=constraint,source='normal' if symbol else 'effect')
        env.passed={'coin'} | (set(cards)-env.taken if symbol else set())
        actor.obs=env.observe()
        actor._filter_controls()
        state=compact(actor.encoder,actor.obs)
        assert state['action_labels']==[f'pick:{i}' for i in range(len(cards))]+['skip'],state['action_labels']
        return state
    # First verify that the ordinary three-card state is reconstructed without stale candidates.
    actual=env.offer['cards']
    restored=make_state('symbols','common',actual)
    original=tensor_batch(enc,[start['state']],'cpu')
    other=tensor_batch(enc,[restored],'cpu')
    assert all(torch.equal(original[k],other[k]) for k in original)
    with torch.inference_mode():
        for kind,cat in [('symbols',CATALOG['symbols']),('items',DATA)]:
            for rarity in list(RARITIES)+(['essence'] if kind=='items' else []):
                keys=sorted(t for t,row in cat.items() if row['rarity']==rarity)
                n=len(keys)
                results=[];skip=[]
                for offset in range(0,n,8):
                    orders=[keys[i:]+keys[:i] for i in range(offset,min(offset+8,n))]
                    states=[make_state(kind,rarity,cards) for cards in orders]
                    batch=tensor_batch(enc,states,'cpu')
                    logits=model(batch)['logits'].double()
                    assert logits.shape==(len(orders),n+1) and torch.isfinite(logits).all()
                    if offset==0:
                        # Diagnostic only. Keep actions and target references unique,
                        # equalize only the candidate slot feature to the middle slot.
                        neutral=tensor_batch(enc,states[:1],'cpu')
                        idx=neutral['action_targets'][0,:n]
                        col=FIELDS.index('slot_index')
                        assert torch.allclose(neutral['token_values'][0,idx,col],torch.arange(n).float().log1p())
                        neutral['token_values'][0,idx,col]=math.log(2)
                        flat=model(neutral)['logits'][0,:n].double().softmax(0).tolist()
                    # Normalize over candidate actions only. Skip is reported separately.
                    for cards,row in zip(orders,logits):
                        probs=dict(zip(cards,row[:-1].softmax(-1).tolist(),strict=True))
                        assert abs(sum(probs.values())-1)<1e-10
                        results.append([probs[t] for t in keys])
                        skip.append(row.softmax(-1)[-1].item())
                entries=[]
                for j,k in enumerate(keys):
                    values=[r[j] for r in results]
                    label=names.get(k,k) if kind=='symbols' else item_names.get(k)
                    if not label:
                        stem=k.removesuffix('_essence')
                        label=item_names.get(stem,stem)+('精华' if k.endswith('_essence') else '')
                    entries.append(dict(id=k,name=label,mean=sum(values)/n,lo=min(values),hi=max(values),
                        raw=values[0],neutral=flat[j],three=baseline.get(k) if kind=='symbols' and rarity=='common' else None))
                assert math.isclose(sum(e['mean'] for e in entries),1.0)
                panel=dict(kind=kind,rarity=rarity,entries=entries,probs=results,skip=skip)
                summary['panels'].append(panel)
                print(kind,rarity,n,'winners',collections.Counter(keys[max(range(n),key=r.__getitem__)] for r in results).most_common(4),'skip',round(sum(skip)/n,4),
                     [(x['id'],round(x['mean']*100,3)) for x in sorted(entries,key=lambda x:-x['mean'])[:5]],flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/'panels.json').write_text(json.dumps(summary,ensure_ascii=False),encoding='utf8')
    template=Path(__file__).with_name('draft_probe.html')
    if template.exists():
        payload=json.dumps(summary,ensure_ascii=False).replace('<',chr(92)+'u003c')
        (args.out/'index.html').write_text(template.read_text(encoding='utf8').replace('__PAYLOAD__',payload),encoding='utf8')

if __name__=='__main__':main()

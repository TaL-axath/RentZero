"""Combine the preselected checkpoint's paired reports without tuning a checkpoint on test seeds."""
from pathlib import Path
import sys,json
import numpy as np
from train_board import write_json
from refresh_board_data import frames_for


def combine(root):
    ref=root/'comparison-first.json'
    if not ref.exists():ref.write_bytes((root/'comparison.json').read_bytes())
    base=json.loads(ref.read_bytes())
    blocks=[json.loads((root/f'confirm-{i}.json').read_bytes()) for i in range(18,22)]
    _,original,sha=frames_for(root,range(18))
    seen=set(original)
    for part in blocks:
        assert part['step']==base['step'] and seen.isdisjoint(part['seeds'])
        seen.update(part['seeds'])
    assert len(seen)==352 and sha==base['source']
    final=dict(base,results={},games=96,boards=0)
    for name,t in base['results'].items():
        a,b,c,r=np.array([row for block in blocks for row in block['rows'][name]]).T
        n=len(a)+t['n'];final['boards']+=n
        def avg(key,v):return float((v.sum()+t['n']*t[key])/n)
        final['results'][name]=dict(n=n,ppo=avg('ppo',a),specialist=avg('specialist',b),
            random=avg('random',r),lead=avg('lead',b-a),loss_before=avg('loss_before',a<0),loss_after=avg('loss_after',b<0),
            higher=t['higher']+int((b>a).sum()),lower=t['lower']+int((b<a).sum()),
            replicate_lead=float((b-a).mean()),neutral_lead_replicate=float((c-a).mean()))
    final['lead']=sum(v['lead'] for v in final['results'].values())/4
    write_json(root/'comparison-all.json',final)
    print(json.dumps(final))


if __name__=='__main__':combine(Path(sys.argv[1]))

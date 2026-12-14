"""Frozen-to-frozen paired income checks, per item. No policy updates."""
from pathlib import Path
import sys,torch,random,json,hashlib
import numpy as np
from board_specialist import BoardNet,VERSION,pack,SYMS,IID
from train_board import BOARD_ITEMS,make_case,move,settle,write_json
from refresh_board import choices,COUNT
from refresh_board_data import frames_for
from frozen_board import controller


@torch.inference_mode()
def compare(root,path,output,repeat=3):
    torch.set_num_threads(1)
    cfg=torch.load(root/'source.pt',map_location='cpu',weights_only=True)['config']
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert (ck['symbols'],ck['items'],ck['version'])==(SYMS,list(IID),VERSION)
    old=controller(cfg)
    assert ck['previous']==cfg['board_specialist']
    new=BoardNet().eval();new.load_state_dict(ck['model'])
    assert torch.count_nonzero(new.context[0].weight[:,COUNT])==0
    frames,seeds,sha=frames_for(root,[1,2])
    assert sha==ck['source']==hashlib.sha256((root/'source.pt').read_bytes()).hexdigest()
    rows={name:[] for name in BOARD_ITEMS}
    rng=random.Random(176387)
    for k in range(repeat):
        for start in range(0,len(frames),16):
            cases=[make_case(f,op,rng.getrandbits(48)) for f in frames[start:start+16] for op in range(4)]
            states=pack([c[0] for c in cases])
            a=choices(old,states);b=choices(new,states)
            before=new(states)
            states[3][:,-3]+=3.25
            torch.testing.assert_close(new(states),before,rtol=0,atol=0)
            for case,x,y in zip(cases,a,b):
                op=case[0][-1]
                if op%2==1:assert x and y
                r=move(op,rng)
                delta={action:settle(case,action) for action in sorted({0,x,y,r})}
                base=delta[0]
                rows[BOARD_ITEMS[op]].append((delta[r]-base,delta[x]-base,delta[y]-base,x!=y))
        print('replicate',k+1,'frames',len(frames),flush=True)
    report={}
    for name,values in rows.items():
        rand,previous,updated,different=np.asarray(values).T
        gap=updated-previous
        report[name]=dict(n=len(values),random=float(rand.mean()),ppo=float(previous.mean()),specialist=float(updated.mean()),
            lead=float(gap.mean()),changed=int(different.sum()),higher=int((gap>0).sum()),lower=int((gap<0).sum()),
            loss_before=float((previous<0).mean()),loss_after=float((updated<0).mean()))
    result=dict(kind='board-refresh',games=len(seeds),boards=sum(len(v) for v in rows.values()),repeat=repeat,
                step=ck['step'],parent=ck['update'],previous=ck['previous']['step'],source=sha,
                weights=hashlib.sha256(path.read_bytes()).hexdigest(),results=report,
                lead=sum(x['lead'] for x in report.values())/4)
    write_json(output,result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':compare(*map(Path,sys.argv[1:4]),int(sys.argv[4]) if len(sys.argv)>4 else 3)

"""Fresh games for a predeclared comparison of the refreshed and counter-neutral policies."""
from pathlib import Path
import sys,torch,json,random,hashlib
import numpy as np
from refresh_board import neutralize,choices
from refresh_board_data import frames_for
from train_board import make_case,settle,BOARD_ITEMS,write_json,pack,move
from board_specialist import BoardNet
from frozen_board import controller


@torch.inference_mode()
def confirm(root,index):
    torch.set_num_threads(1)
    frames,seeds,source=frames_for(root,[index])
    cfg=torch.load(root/'source.pt',map_location='cpu',weights_only=True)['config']
    ck=torch.load(root/'cpu-v2'/'best.pt',map_location='cpu',weights_only=True)
    assert ck['source']==source
    old=controller(cfg)
    neutral=BoardNet().eval();neutral.load_state_dict(old.state_dict());neutralize(neutral)
    new=BoardNet().eval();new.load_state_dict(ck['model'])
    rng=random.Random(9826133+index)
    rows={name:[] for name in BOARD_ITEMS}
    for rep in range(3):
        for j in range(0,len(frames),16):
            cases=[make_case(f,op,rng.getrandbits(48)) for f in frames[j:j+16] for op in range(4)]
            batch=pack([case[0] for case in cases])
            a,b,c=[choices(model,batch) for model in (old,new,neutral)]
            for case,x,y,z in zip(cases,a,b,c):
                op=case[0][-1]
                r=move(op,rng)
                outcomes={k:settle(case,k) for k in sorted({0,x,y,z,r})}
                rows[BOARD_ITEMS[op]].append([outcomes[k]-outcomes[0] for k in (x,y,z,r)])
        print('rep',rep+1,flush=True)
    write_json(root/f'confirm-{index}.json',dict(rows=rows,seeds=sorted(seeds),step=ck['step']))


if __name__=='__main__':confirm(Path(sys.argv[1]),int(sys.argv[2]))

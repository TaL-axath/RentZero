"""Generate paired, same-spin income labels. Never use validation or test games."""
import sys,pickle,random,time,os
from pathlib import Path
import torch
from frozen_board import controller
from train_board import make_case,settle,pack,move


def bank(root,i):
    path=root/f'bank-{i:03}.pkl'
    limit=time.monotonic()+600
    while not path.exists():
        if time.monotonic()>limit or (root/'STOP').exists():raise RuntimeError('Missing bank shard')
        time.sleep(1)
    return pickle.loads(path.read_bytes())


def frames_for(root,ids):
    source=None;seen=set();frames=[]
    for i in ids:
        sh=bank(root,i)
        if source is None:source=sh['source']
        if source!=sh['source'] or seen.intersection(sh['seeds']):raise ValueError('Mixed or duplicate source')
        seen.update(sh['seeds']);frames+=sh['frames']
    return frames,seen,source


@torch.inference_mode()
def generate(root,worker):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg=torch.load(root/'source.pt',map_location='cpu',weights_only=True)['config']
    net=controller(cfg)
    start=time.monotonic()
    # Each shard is private, 0 for validation, 1-2 for final test.
    for shard in range(3+worker,18,5):
        frames,seeds,source=frames_for(root,[shard])
        for block in range(4):
            path=root/f'labels-{shard:02}-{block}.pt'
            if path.exists():continue
            rng=random.Random(8921902+shard*17+block)
            chunks=[]
            for _ in range(25):
                if (root/'STOP').exists():return
                cases=[make_case(rng.choice(frames),op%4,rng.getrandbits(48)) for op in range(32)]
                states=pack([case[0] for case in cases])
                scores=net(states)
                scores[:,0]=-torch.inf
                top=scores.topk(8,dim=1).indices.tolist()
                actions=[];gains=[]
                for case,ranked in zip(cases,top):
                    op=case[0][-1]
                    a=ranked[0];b=rng.choice(ranked[1:(4 if op<2 else 8)])
                    c=move(op,rng)
                    while c in (a,b):c=move(op,rng)
                    base=settle(case,0)
                    actions.append((a,b,c))
                    gains.append([settle(case,x)-base for x in (a,b,c)])
                # Keep the public v1 tensor layout, removing the timing feature.
                states[3][:,-3]=0
                chunks.append((*states,torch.tensor(actions),torch.tensor(gains,dtype=torch.float32)))
            tmp=path.with_suffix('.tmp')
            torch.save(dict(source=source,data=tuple(torch.cat(xs) for xs in zip(*chunks))),tmp)
            os.replace(tmp,path)
            print(shard,block,round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':generate(Path(sys.argv[1]),int(sys.argv[2]))

"""Warm-start a board-only income model. Source is an immutable local PPO snapshot."""
from pathlib import Path
import os,random,time,json,sys,math,hashlib
from copy import deepcopy
import numpy as np
import torch
from torch.nn import functional as F
from board_specialist import BoardNet,pack,SYMS,IID,VERSION
from frozen_board import controller
from refresh_board_data import frames_for
from train_board import build_validation,settle,write_json,BOARD_ITEMS,DATA

COUNT=len(IID)+45


def neutralize(net):
    # Replace the v1 counter by the average at which the device is offered.
    # Its column is kept for compatibility, and remains identically zero.
    with torch.no_grad():
        w=net.context[0].weight
        for i,name in enumerate(BOARD_ITEMS):
            average=(DATA[name]['values'][0]-1)*(.5 if i%2 else 1.) if i<2 or i==3 else 0.
            w[:,len(IID)+38+i].add_(w[:,COUNT],alpha=average/7)
        w[:,COUNT].zero_()


@torch.inference_mode()
def choices(net,states):
    scores=net(states)
    # Ordinary devices can skip. Essences must return the best non-skip proposal.
    scores[states[-1]%2==1,0]=-torch.inf
    return scores.argmax(1).tolist()


@torch.inference_mode()
def validate(net,cases,cache):
    net.eval()
    groups={name:[] for name in BOARD_ITEMS}
    for pos in range(0,len(cases),64):
        batch=cases[pos:pos+64]
        actions=choices(net,pack([c[0] for c,_,_ in batch]))
        for j,(a,(case,base,rnd)) in enumerate(zip(actions,batch)):
            key=(pos+j,a)
            if key not in cache:cache[key]=settle(case,a)-base if a else 0
            groups[BOARD_ITEMS[case[0][-1]]].append((cache[key],rnd,int(a!=0)))
    report={}
    for name,values in groups.items():
        gain,rand,use=np.array(values).T
        report[name]=dict(n=len(values),gain=float(gain.mean()),random_gain=float(rand.mean()),
            better_than_random=float((gain-rand).mean()),use=float(use.mean()),median=float(np.median(gain)),
            loss_rate=float((gain<0).mean()))
    return report


def train(root):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    seed=63372;torch.manual_seed(seed)
    folder=root/'cpu-v2';folder.mkdir(exist_ok=True)
    if (folder/'latest.pt').exists():raise ValueError('Choose a fresh output directory')
    src=root/'source.pt';blob=torch.load(src,map_location='cpu',weights_only=True)
    source=hashlib.sha256(src.read_bytes()).hexdigest()
    teacher=controller(blob['config'])
    net=BoardNet();net.load_state_dict(teacher.state_dict());neutralize(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.0001)
    frames,seeds,sha=frames_for(root,range(3,18))
    val,vseeds,vsha=frames_for(root,[0])
    _,test,tsha=frames_for(root,[1,2])
    assert source==sha==vsha==tsha and len(seeds|vseeds|test)==288
    batch=64;steps=2250;interval=150
    def log(row):
        msg=json.dumps(row,allow_nan=False)
        with (folder/'metrics.jsonl').open('a',encoding='utf8') as f:f.write(msg+'\n')
        print(msg,flush=True)
    write_json(folder/'plan.json',dict(steps=steps,batch=batch,eval_every=interval))
    log(dict(source=blob['update'],device='cpu',parameters=sum(p.numel() for p in net.parameters()),version=VERSION,
        previous=blob['config']['board_specialist']['step'],step=0,train=len(frames),heldout=len(val),paired_moves=3))
    cases=build_validation(val,1024,seed+1000);cache={}
    ref=validate(teacher,cases,cache)
    write_json(folder/'baseline.json',ref)
    limit=time.monotonic()+600
    while len(list(root.glob('labels-*.pt')))<60:
        if (root/'STOP').exists():return
        if time.monotonic()>limit:raise RuntimeError('Incomplete training set')
        time.sleep(1)
    chunks=[]
    for path in sorted(root.glob('labels-*.pt')):
        d=torch.load(path,weights_only=True,map_location='cpu')
        assert d['source']==source
        chunks.append(d['data'])
    tensors=tuple(torch.cat(rows) for rows in zip(*chunks))
    del chunks
    size=len(tensors[0])
    assert size==48000 and not tensors[3][:,-3].any()
    start=time.monotonic();best=-math.inf
    def save(name):
        assert torch.count_nonzero(net.context[0].weight[:,COUNT])==0
        tmp=folder/(name+'.tmp')
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),step=step,best=best,version=VERSION,
            source=source,symbols=SYMS,items=list(IID),samples=batch*step,update=blob['update'],
            previous=blob['config']['board_specialist'],objective='income-only-paired-v2'),tmp)
        os.replace(tmp,folder/name)
    logs=[]
    for step in range(1,steps+1):
        if (root/'STOP').exists() or (folder/'STOP').exists():return
        pos=((step-1)*batch)%size
        if pos==0:order=torch.randperm(size)
        idx=order[pos:pos+batch]
        *states,actions,y=[t[idx] for t in tensors]
        net.train()
        pred=net(states).gather(1,actions)
        # Absolute advantage calibrates the proposed gain. Within-board differences
        # also train ranking without rewarding a uniformly lucrative board.
        base=F.smooth_l1_loss(pred,y.clamp(-60,60),beta=6.)
        delta=pred[:,0:1]-pred[:,1:]
        pair=F.smooth_l1_loss(delta,(y[:,0:1]-y[:,1:]).clamp(-60,60),beta=6.)
        loss=base+.35*pair
        opt.param_groups[0]['lr']=.00007+.00043*.5*(1+math.cos(math.pi*step/steps))
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
        logs.append(float(loss.detach()))
        if step==1 or step%25==0:
            row=dict(step=step,samples=batch*step,train_frames=len(frames),games=len(seeds),validation_games=len(vseeds),
                loss=sum(logs)/len(logs),epsilon=1/3,samples_per_second=step*batch/(time.monotonic()-start))
            logs.clear()
            if step==1 or step%interval==0:
                result=validate(net,cases,cache)
                score=sum(v['better_than_random'] for v in result.values())/4
                row.update(validation=result,gain_over_random=score)
                if score>best:
                    best=score;save('best.pt')
                write_json(folder/'validation.json',row)
            row['best_gain_over_random']=best
            save('latest.pt');write_json(folder/'status.json',row);log(row)


if __name__=='__main__':train(Path(sys.argv[1]))

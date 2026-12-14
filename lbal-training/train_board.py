"""Independent CPU contextual bandit. One sampled move and a skip control per board.
Only load trusted banks produced locally by board_bank.py.
"""
import argparse,json,os,pickle,random,time,math
from pathlib import Path
from collections import deque
from types import SimpleNamespace
import torch
import numpy as np
from board_specialist import BoardNet,pack,encode,VERSION,LABELS,SYMS,IID
from pure_controls import BOARD_ITEMS,modify_board,start_board
from pure_items import Item,DATA
from pure_logic import Symbol

def make_case(frame,op,seed):
    run=pickle.loads(frame)
    # Seed a new hypothetical board. Never expose the draw order to the network.
    run.rng.seed(seed)
    name=BOARD_ITEMS[op]
    v=DATA[name]['values']
    saved=v[0]-1 if name=='oil_can' else (seed//17)%v[0] if name.endswith('_essence') else 0
    run.items=[it for it in run.items if it.type not in BOARD_ITEMS]+[Item(name,saved_value=saved)]
    env=SimpleNamespace(run=run)
    assert start_board(env)
    run.prepare_spin()
    assert env.board_queue==[name]
    board=[dict(position=i,symbol=(run.inventory[idx] if idx is not None else Symbol('empty')).rule_state())
           for i,idx in enumerate(run.pending_spin['mapping'])]
    obs=dict(decision_context=dict(board=board,board_items=[name],board_multipliers=[]),
             items=[vars(x) for x in run.items],symbols=[s.rule_state() for s in run.inventory],
             rent_paid=run.rent_paid,spins_left=run.spins_left,persistent=run.persistent,
             boss=dict(fine_print=run.boss.fine_print,active=run.boss.active))
    return encode(obs),pickle.dumps(env,protocol=5),seed^0x507AF


def settle(case,action):
    _,blob,seed=case
    env=pickle.loads(blob)
    if action and not (1<=action<=5 if env.board_queue[0].startswith('oil_can') else 6<=action<len(LABELS)):
        raise ValueError('Wrong operation type')
    modify_board(env,LABELS[action])
    # Re-spinning consumes RNG. Couple settlement randomness only AFTER reel draws.
    env.run.rng.seed(seed)
    return env.run.complete_spin(board_multipliers=env.board_multipliers).income


def move(op,rng):
    return rng.randrange(1,6) if op<2 else rng.randrange(6,len(LABELS))


def write_json(path,row):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(row,allow_nan=False),encoding='utf8')
    os.replace(temp,path)


def build_validation(frames,n,seed):
    rng=random.Random(seed)
    result=[]
    for i in range(n):
        op=i%4
        case=make_case(rng.choice(frames),op,rng.getrandbits(48))
        base=settle(case,0)
        action=move(op,rng)
        result.append((case,base,settle(case,action)-base))
    return result


@torch.inference_mode()
def evaluate(net,validation):
    net.eval()
    rows={name:[] for name in BOARD_ITEMS}
    for i in range(0,len(validation),32):
        chunk=validation[i:i+32]
        actions=net(pack([c[0] for c,_,_ in chunk])).argmax(1).tolist()
        for action,(case,base,random_delta) in zip(actions,chunk):
            gain=settle(case,action)-base if action else 0
            rows[BOARD_ITEMS[case[0][-1]]].append((gain,random_delta,int(action!=0)))
    report={}
    for name,values in rows.items():
        g,r,use=np.asarray(values).T
        report[name]=dict(n=len(values),gain=g.mean().item(),random_gain=r.mean().item(),
                          better_than_random=(g-r).mean().item(),use=use.mean().item(),
                          loss_rate=(g<0).mean().item(),median=float(np.median(g)))
    return report


def train(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng=random.Random(args.seed)
    torch.manual_seed(args.seed)
    root=args.bank
    folder=root/args.name
    folder.mkdir(exist_ok=True)
    if (folder/'latest.pt').exists() and not args.resume:raise ValueError('Use --resume or a new name')
    net=BoardNet()
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=1e-4)
    steps=0;best=-math.inf
    heldout=pickle.loads((root/'bank-000.pkl').read_bytes())
    source=heldout['source']
    if args.resume:
        ck=torch.load(folder/'latest.pt',map_location='cpu',weights_only=True)
        assert (ck['source'],ck['version'],ck['symbols'],ck['items'])==(source,VERSION,SYMS,list(IID))
        net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        steps=ck['step'];best=ck['best'];rng.setstate(ck['rng'])
    def save(path):
        tmp=path.with_suffix('.tmp')
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),step=steps,best=best,
                        version=VERSION,source=source,symbols=SYMS,items=list(IID),rng=rng.getstate(),
                        samples=steps*args.batch,update=heldout['update']),tmp)
        os.replace(tmp,path)
    frames=[];seen=set(heldout['seeds']);loaded={'bank-000.pkl'}
    def refresh():
        for path in sorted(root.glob('bank-*.pkl')):
            if path.name in loaded:continue
            data=pickle.loads(path.read_bytes())
            assert data['source']==source and seen.isdisjoint(data['seeds'])
            seen.update(data['seeds']);frames.extend(data['frames']);loaded.add(path.name)
    refresh()
    if not frames:raise ValueError('Need a training shard plus a held-out shard')
    # Keep dashboard history in the job directory even without stdout redirection.
    history=folder/'metrics.jsonl'
    def log(record):
        line=json.dumps(record,allow_nan=False)
        with history.open('a',encoding='utf8') as f:f.write(line+'\n')
        print(line,flush=True)
    write_json(folder/'plan.json',dict(steps=args.steps,batch=args.batch,eval_every=args.eval_every))
    log(dict(parameters=sum(p.numel() for p in net.parameters()),device='cpu',version=VERSION,
             source=heldout['update'],step=steps,train=len(frames),heldout=len(heldout['frames'])))
    validation=build_validation(heldout['frames'],args.validation,args.seed+1000)
    start=time.monotonic();initial=steps
    replay=deque(maxlen=8192)
    logs=[]
    while steps<args.steps and not (folder/'STOP').exists() and not (root/'STOP').exists():
        if steps%25==0:refresh()
        cases=[make_case(rng.choice(frames),i%4,rng.getrandbits(48)) for i in range(args.batch)]
        states=[c[0] for c in cases]
        with torch.no_grad():
            net.eval()
            q=net(pack(states))
            q[:,0]=-torch.inf
            exploit=q.argmax(1).tolist()
        eps=max(.4,1.-steps/1000)
        examples=[]
        for case,best_move in zip(cases,exploit):
            state=case[0]
            action=move(state[-1],rng) if rng.random()<eps else best_move
            gain=settle(case,action)-settle(case,0)
            examples.append((state,action,gain))
        train_batch=examples+rng.sample(list(replay),min(len(replay),args.batch))
        replay.extend(examples)
        states,actions,returns=zip(*train_batch)
        net.train()
        values=net(pack(states)).gather(1,torch.tensor(actions)[:,None]).squeeze(1)
        target=torch.tensor(returns,dtype=torch.float32).clamp(-60,60)
        loss=torch.nn.functional.smooth_l1_loss(values,target,beta=6.)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step();steps+=1
        logs.append(loss.item())
        if steps%25==0 or steps==args.steps or steps==initial+1 or steps%args.eval_every==0:
            row=dict(step=steps,samples=steps*args.batch,train_frames=len(frames),games=len(seen)-len(heldout['seeds']),
                     validation_games=len(heldout['seeds']),epsilon=eps,loss=sum(logs)/len(logs),
                     samples_per_second=(steps-initial)*args.batch/max(.001,time.monotonic()-start))
            logs.clear()
            if steps%args.eval_every==0 or steps==args.steps or steps==initial+1:
                result=evaluate(net,validation)
                score=sum(r['better_than_random'] for r in result.values())/4
                row.update(validation=result,gain_over_random=score)
                if score>best:
                    best=score;save(folder/'best.pt')
                write_json(folder/'validation.json',row)
            row['best_gain_over_random']=best
            save(folder/'latest.pt')
            write_json(folder/'status.json',row)
            log(row)
    if steps>initial:save(folder/'latest.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bank',type=Path)
    p.add_argument('--name',default='cpu-v1')
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--eval-every',type=int,default=200)
    p.add_argument('--validation',type=int,default=512)
    p.add_argument('--seed',type=int,default=33701)
    p.add_argument('--lr',type=float,default=.0015)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.batch%4 or a.validation%4 or min(a.batch,a.validation,a.steps,a.eval_every)<1:p.error('Use positive sizes and batches/validation divisible by four')
    train(a)

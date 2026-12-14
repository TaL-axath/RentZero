"""Paired one-spin check on independent F20 games. No action search."""
from pathlib import Path
import argparse,random,pickle,hashlib,json
import numpy as np
import torch
from training_workers import Actor,compact
from training_model import PolicyValueNet,StateEncoder,tensor_batch
from board_specialist import SYMS,IID,VERSION,LABELS,BoardNet,encode,pack
from train_board import make_case,settle,move,write_json
from pure_controls import BOARD_ITEMS


class Capture(Actor):
    def _step(self,action):
        if action=='spin' and self.env.run.rent_paid and self.audit.random()<.60:
            self.cases.append(pickle.dumps(self.env,protocol=5))
        return super()._step(action)


@torch.inference_mode()
def check(args):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    ck=torch.load(args.specialist,weights_only=True,map_location='cpu')
    assert (ck['version'],ck['symbols'],ck['items'])==(VERSION,SYMS,list(IID))
    same_parent=hashlib.sha256(args.parent.read_bytes()).hexdigest()==ck['source']
    net=BoardNet().eval();net.load_state_dict(ck['model'])
    b=torch.load(args.parent,weights_only=True,map_location='cpu')
    cfg=dict(b['config'],state_curriculum=None,environment_seed_offset=2500000000)
    enc=StateEncoder()
    model=PolicyValueNet(enc,cfg['model']).eval();model.load_state_dict(b['model'])
    plan=dict(floors=[20],weights=[1])
    def select(states):
        x=tensor_batch(enc,states,'cpu',compact_actions=True)
        actions=model(x,compact_attributes=True)['logits'].argmax(1).tolist()
        return [s['action_labels'][i] for s,i in zip(states,actions)]
    active=[];pool=[]
    for i in range(args.games):
        a=Capture(args.seed+i,cfg);a.audit=random.Random(args.seed+i);a.cases=pool
        active.append((a,a.reset(plan)['state']))
    while active:
        choices=select([s for a,s in active])
        keep=[]
        for (a,s),act in zip(active,choices):
            r=a.step(act,plan)
            if not r['done']:keep.append((a,r['state']))
        active=keep
    rng=random.Random(args.seed+900)
    rng.shuffle(pool)
    stats={name:[] for name in BOARD_ITEMS}
    for start in range(0,len(pool),16):
        batch=[];cases=[]
        for idx,blob in enumerate(pool[start:start+16],start):
            env=pickle.loads(blob)
            case=make_case(pickle.dumps(env.run,protocol=5),idx%4,rng.getrandbits(48))
            sim=pickle.loads(case[1])
            env.run=sim.run;env.board_queue=sim.board_queue;env.board_multipliers=sim.board_multipliers
            env.just_added_items.clear()
            env.credit_essence_bonus=any(it.type=='credit_card_essence' and not it.disabled for it in env.run.items)
            obs=env.observe()
            for x,y in zip(case[0],encode(obs)):np.testing.assert_array_equal(x,y)
            assert obs['actions']==[LABELS[0]]+(LABELS[1:6] if idx%4<2 else LABELS[6:])
            batch.append(compact(a.encoder,obs));cases.append(case)
        policies=select(batch)
        predicted=net(pack([c[0] for c in cases])).argmax(1).tolist()
        for case,policy,chosen in zip(cases,policies,predicted):
            op=case[0][-1];parent=LABELS.index(policy)
            base=settle(case,0)
            d=[settle(case,x)-base for x in (move(op,rng),parent,chosen)]
            stats[BOARD_ITEMS[op]].append(d+[parent!=0,chosen!=0])
    report=dict(games=args.games,seed=args.seed,boards=len(pool),step=ck['step'],parent=b['update'],same_parent=same_parent,results={})
    for name,rows in stats.items():
        data=np.asarray(rows)
        report['results'][name]=dict(n=len(rows),**dict(zip(('random','ppo','specialist','ppo_use','specialist_use'),data.mean(0).tolist())),
            better=float(np.mean(data[:,2]>data[:,1])),worse=float(np.mean(data[:,2]<data[:,1])))
    print(json.dumps(report))
    write_json(args.out,report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('parent','specialist','out'):p.add_argument(key,type=Path)
    p.add_argument('--games',type=int,default=16)
    p.add_argument('--seed',type=int,default=8572101)
    check(p.parse_args())

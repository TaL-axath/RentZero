"""Build a private spin-state bank from frozen F20 policies, never the live sampler."""
from pathlib import Path
import argparse,json,pickle,random,os,time,hashlib
from collections import Counter
from training_workers import Actor
from training_model import PolicyValueNet,StateEncoder,tensor_batch
from pure_controls import BOARD_ITEMS
import torch


class Source(Actor):
    def _step(self,action):
        if action=='spin' and self.env.run.rent_paid>=1 and self.draw.random()<.35:
            self.frames.append(pickle.dumps(self.env.run,protocol=5))
        if self.obs['decision_context']['offer_kind']=='items':
            for card in self.obs['cards']:
                name=card['type']
                if card['selectable'] and name in BOARD_ITEMS:
                    self.items[name]['offered']+=1
                    self.items[name]['picked']+=int(action=='pick:'+str(card['slot']))
        if self.obs['phase']=='board_modify':
            name=self.obs['decision_context']['board_items'][0]
            self.items[name]['boards']+=1
            self.items[name]['played']+=int(action!='board_skip')
        return super()._step(action)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    b=torch.load(args.source,map_location='cpu',weights_only=True)
    enc=StateEncoder()
    assert b['schema_sha256']==enc.fingerprint
    cfg=dict(b['config'],state_curriculum=None,environment_seed_offset=1800000000)
    if not Path(__file__).with_name('native-hotspots-manifest.json').exists():
        cfg['native_hotspots']=False
    model=PolicyValueNet(enc,cfg['model']).eval()
    model.load_state_dict(b['model'])
    plan=dict(floors=[20],weights=[1])
    root=args.out
    root.mkdir(parents=True,exist_ok=True)
    sha=hashlib.sha256(args.source.read_bytes()).hexdigest()
    start=time.monotonic()
    seen=set()
    for shard in range(args.start,args.start+args.shards):
        if (root/'STOP').exists():break
        path=root/f'bank-{shard:03}.pkl'
        if path.exists():
            data=pickle.loads(path.read_bytes())
            assert data['source']==sha
            seen.update(data['seeds'])
            continue
        items={t:Counter() for t in BOARD_ITEMS}
        active=[];frames=[];seeds=[]
        for i in range(args.batch):
            seed=args.seed+shard*args.batch+i
            a=Source(seed,cfg)
            a.frames=frames;a.items=items;a.draw=random.Random(seed)
            state=a.reset(plan)['state']
            assert a.game_seed not in seen
            seen.add(a.game_seed);seeds.append(a.game_seed)
            active.append((a,state))
        wins=0
        while active:
            states=[s for _,s in active]
            x=tensor_batch(enc,states,'cpu',compact_actions=True)
            from removal_policy import greedy_actions
            choices=greedy_actions(model,model(x,compact_attributes=True)['logits'],x).tolist()
            keep=[]
            for (a,s),idx in zip(active,choices):
                r=a.step(s['action_labels'][idx],plan)
                if r['done']:wins+=int(r['episode']['won'])
                else:keep.append((a,r['state']))
            active=keep
        log=dict(shard=shard,source=sha,update=b['update'],games=len(seeds),wins=wins,
                 items=items,states=len(frames),elapsed=round(time.monotonic()-start,2))
        tmp=path.with_suffix('.tmp')
        tmp.write_bytes(pickle.dumps(dict(log,seeds=seeds,frames=frames),protocol=5))
        os.replace(tmp,path)
        print(json.dumps(log),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=708210)
    p.add_argument('--shards',type=int,default=16)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--batch',type=int,default=16)
    main(p.parse_args())

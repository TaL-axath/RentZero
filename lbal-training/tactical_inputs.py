"""Cache only pre-decision features, built from a frozen policy and public state."""
import tactical_bank as T
import tactical_fork as F
import torch,numpy as np, json, argparse
from pathlib import Path
from collections import Counter

class Inputs:
    def __init__(self,policy):
        self.policy=policy
        self.z=None
        # The per-action vector before any policy or value head.
        self.hook=policy.model.policy[0].register_forward_pre_hook(self.read)
    def read(self,module,args):self.z=args[0]
    def close(self):self.hook.remove()
    @torch.inference_mode()
    def infer(self,states):
        b=T.tensor_batch(self.policy.enc,states,'cpu')
        out=self.policy.model(b,predict_rent=True,compact_attributes=True)
        ix=T.greedy_actions(self.policy.model,out['logits'],b).tolist()
        return ix,b,out,self.z
    @staticmethod
    def pair(o,labels,ids,b,out,z,i):
        # No outcome, rollout ID, stored slot, original random stream or training metadata.
        cost=o['decision_context']['token_costs'];ctx=o['decision_context'];res=o['resources']
        n=len(o['symbols'])
        count=len(o['cards'])
        kind='remove' if labels[ids[0]]=='spin' else 'roll'
        left=o['spins_left']
        logits=out['logits'][i,:len(labels)]
        probs=logits.softmax(-1)
        base=ids[0]
        global_row=[n/20,max(0,n-20)/10,max(0,20-n)/10,left/10,o['rent_paid']/12,
                    min(3,o['coins']/max(1,o['rent'] or 1)),res['removals']/4,res['rerolls']/4,
                    cost['removal'],cost['reroll'],count/3,ctx['offer_source']=='post_rent',
                    ctx['offer_source']=='reroll',min(6,ctx['rarity_multiplier']),
                    labels[base]=='skip',o['boss']['active'],o['boss']['hp']/1500,
                    float(out['values'][i,0]),float(out['rent'][i].sigmoid()),
                    float(probs[base]),float((probs*probs).sum())]
        # Paired features for the legal reference action and one spend action.
        def encode(j):
            extra=[float(probs[j]),float((logits[j]-logits[base]).clamp(-10,10))/10,
                   float(out['action_rent'][i,j].sigmoid())]
            return torch.cat([torch.tensor(global_row+extra,dtype=torch.float32),
                              b['budget'][i,base],b['budget'][i,j],
                              b['relations'][i,base,:44],b['relations'][i,j,:44],
                              b['economics'][i,base,:28],b['economics'][i,j,:28],
                              z[i,base],z[i,j]]).numpy()
        return np.stack([encode(j) for j in ids[1:]])

def build(root,checkpoint,shards):
    cfg=json.loads((root/'bank.json').read_text())
    assert cfg['checkpoint']==T.digest(checkpoint) and cfg['env']==T.environment_fingerprint()
    p=T.Policy(checkpoint,cfg['native'])
    a=T.Actor(893,p.config); net=Inputs(p)
    result={};match=Counter()
    for part in range(shards):
        import pickle
        rows=pickle.loads((root/f'bank-{part:04d}.pkl').read_bytes())
        for start in range(0,len(rows),32):
            chunk=rows[start:start+32];states=[];obs=[]
            for r in chunk:
                T.restore(a,r)
                obs.append(a.obs);states.append(T.encode(a))
            indices,b,out,z=net.infer(states)
            for i,r in enumerate(chunk):
                ids=[r['labels'].index(m) for m in r['moves']]
                match[ids[r['base']]==indices[i]]+=1
                x=net.pair(obs[i],r['labels'],ids,b,out,z,i)
                assert np.isfinite(x).all()
                key=r['ep'],r['id']
                assert key not in result
                result[key]=x
        print(part+1,len(result),match,flush=True)
    net.close()
    T.save(root/'features.pkl',dict(bank=cfg,features=result))
    T.save(root/'features.json',dict(states=len(result),dim=x.shape[1],matched=match[True],unmatched=match[False]))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=T.ROOT)
    p.add_argument('--checkpoint',type=Path,default=T.DEFAULT)
    p.add_argument('--shards',type=int,default=24)
    a=p.parse_args()
    build(a.root,a.checkpoint,a.shards)

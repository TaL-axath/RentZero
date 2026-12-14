"""Paired F20 prefix to fifth payment. Force a spin only when a greedy removal would leave an already short board shorter."""
import sys,torch
from copy import deepcopy
from training_model import StateEncoder,PolicyValueNet,tensor_batch
from training_workers import Actor
from collections import Counter
from statistics import mean

@torch.inference_mode()
def run(path,n):
    torch.set_num_threads(1)
    b=torch.load(path,map_location='cpu',weights_only=True)
    cfg=b['config'];enc=StateEncoder();m=PolicyValueNet(enc,cfg['model']).eval();m.load_state_dict(b['model'])
    plan=dict(floors=[20],weights=[1]);res={};first={};diff=[];targets=Counter()
    for start in range(0,n,32):
        live=[]
        for i in range(start,min(start+32,n)):
            a=Actor(872156+i,cfg)
            live.append((i,0,a,a.reset(plan)['state']))
        while live:
            states=[r[-1] for r in live]
            from removal_policy import greedy_actions
            batch=tensor_batch(enc,states,'cpu',compact_actions=True)
            scores=m(batch,compact_attributes=True)['logits']
            out=[]
            for (i,mode,a,s),k in zip(live,greedy_actions(m,scores,batch).tolist()):
                choice=s['action_labels'][k]
                short=len(a.obs['symbols'])<20 and choice.startswith('remove:')
                if short:
                    assert 'spin' in a.obs['actions']
                    if mode:choice='spin'
                    elif i not in first:
                        token=a.obs['symbols'][int(choice.split(':')[1])]['type'];targets[token]+=1
                        first[i]=token
                        # Copy only mutable game state, keep the trained network shared.
                        alt=deepcopy(a,{id(a.board_net):a.board_net,id(a.encoder):a.encoder,id(a.config):a.config})
                        t=alt.step('spin',plan)
                        if not t['done'] and alt.obs['rent_paid']<5:out.append((i,1,alt,t['state']))
                        else:raise AssertionError('Unexpected terminal before rent decision')
                        r=a.step(choice,plan)
                        if 'spin' in a.obs['actions'] and t['income'] is not None:
                            clone=deepcopy(a,{id(a.board_net):a.board_net,id(a.encoder):a.encoder,id(a.config):a.config})
                            j=clone.step('spin',plan)
                            if j['income'] is not None:diff.append((token,t['income']-j['income']))
                        out.append((i,mode,a,r['state']))
                        continue
                row=a.step(choice,plan)
                if row['done'] or a.obs['rent_paid']>=5:
                    res[i,mode]=(int(not row['done']),a.obs['coins'] if not row['done'] else None)
                else:out.append((i,mode,a,row['state']))
            live=out
        print('done',start+32,'affected',len(first),flush=True)
    paired=[(res[i,0],res[i,1]) for i in first]
    gains=[t[1]-s[1] for s,t in paired if s[0] and t[0]]
    print('update',b['update'],'games',n,'affected',len(first),'targets',targets)
    print('paired fifth pay',Counter((s[0],t[0]) for s,t in paired),'both paid',len(gains),'mean coins diff',mean(gains) if gains else None)
    print('next spin net diff',len(diff),mean(d for _,d in diff) if diff else None)
    print('mean next spin gap on starter',[(k,len(v),mean(v)) for k in ('coin','flower','cherry') if (v:=[d for name,d in diff if name==k])])
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))

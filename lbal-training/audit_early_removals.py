"""Greedy before/after decisions on identical states. The older model drives play."""
from collections import Counter,defaultdict
import torch,sys,random,json
from training_workers import Actor
from training_model import StateEncoder,PolicyValueNet,tensor_batch


@torch.inference_mode()
def audit(src,dst,n=160,cache=None):
    torch.set_num_threads(1)
    models=[];enc=StateEncoder()
    for f in (src,dst):
        b=torch.load(f,map_location='cpu',weights_only=True)
        cfg=b['config']
        model=PolicyValueNet(enc,cfg['model']).eval()
        model.load_state_dict(b['model'])
        print('update',b['update'],flush=True)
        models.append(model)
    plan=dict(floors=[20],weights=[1])
    data=defaultdict(Counter);targets=defaultdict(Counter);games=defaultdict(set)
    keep=[];sample=random.Random(391)
    def forward(net,states):
        from removal_policy import greedy_actions
        b=tensor_batch(enc,states,'cpu',compact_actions=True)
        logits=net(b,compact_attributes=True)['logits']
        return list(zip(logits.softmax(1),greedy_actions(net,logits,b).tolist()))
    for begin in range(0,n,32):
        actors=[Actor(872156+i,cfg) for i in range(begin,min(n,begin+32))]
        live=[(a,a.reset(plan)['state']) for a in actors]
        while live:
            states=[s for _,s in live]
            if begin==0 and cache:
                keep.extend(states)
            prob=forward(models[0],states)
            test=[i for i,(_,s) in enumerate(live) if any(x.startswith('remove:') for x in s['action_labels'])]
            alt=dict(zip(test,forward(models[1],[states[i] for i in test]))) if test else {}
            following=[]
            for i,(a,s) in enumerate(live):
                labels=s['action_labels'];choice=labels[prob[i][1]]
                if i in alt and a.obs['rent_paid']<5:
                    inventory=a.obs['symbols'];size=len(inventory)
                    assert 'spin' in labels
                    band='below20' if size<20 else 'at20' if size==20 else 'over20'
                    inds=[j for j,label in enumerate(labels) if label.startswith('remove:')]
                    for name,(pr,index) in [('before',prob[i]),('after',alt[i])]:
                        k=name+'_'+band
                        move=labels[index]
                        data[k]['opportunities']+=1
                        data[k]['mass']+=float(pr[inds].sum())
                        spin=pr[labels.index('spin')];best=pr[inds].max()
                        data[k]['spin']+=float(spin)
                        data[k]['best_vs_spin']+=float(best/(best+spin).clamp_min(1.e-30))
                        data[k]['max_spin']=max(data[k]['max_spin'],float(spin))
                        data[k]['num_targets']+=len(inds)
                        if move.startswith('remove:'):
                            data[k]['greedy']+=1;games[k].add(a.game_seed)
                            target=inventory[int(move.split(':')[1])]['type']
                            targets[k][target]+=1
                            if size<20:data[k]['empty_slots']+=20-size
                row=a.step(choice,plan)
                if not row['done'] and (a.obs['rent_paid']<5 or begin==0 and cache):
                    following.append((a,row['state']))
            live=following
        if begin==0 and cache:
            import pickle
            sample.shuffle(keep)
            with open(cache,'wb') as fh:pickle.dump(keep,fh)
            print('benchmark saved',len(keep),flush=True)
        print('games',begin+len(actors),flush=True)
    for k,c in data.items():
        print(k,dict(c),'games',len(games[k]),'mean mass',round(c['mass']/c['opportunities'],5),'targets',targets[k].most_common(15))


if __name__=='__main__':audit(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4] if len(sys.argv)>4 else None)

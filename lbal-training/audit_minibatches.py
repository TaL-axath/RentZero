"""Offline PPO batch audit. No optimizer steps or changes to the running job."""
import sys,json
import numpy as np
import torch
from train import minibatches,Actor,StateEncoder,PolicyValueNet,tensor_batch,token_count


def balanced(lengths,order,size,budget):
    # Start with the same length buckets. Pool the tail with its predecessor
    # and split evenly when the longer padded shape fits the memory budget.
    grouped=[]
    for ids in order:
        if grouped and len(ids)<size:
            left=grouped[-1]
            cap=budget//max(lengths[ids])
            n=min(cap,(len(left)+len(ids))//2)
            if len(ids)<n and n<=cap and len(left)+len(ids)-n<=size:
                both=np.r_[left,ids]
                grouped[-1]=both[:-n];ids=both[-n:]
        grouped.append(ids)
    return grouped


@torch.inference_mode()
def main(before,after):
    torch.set_num_threads(1);torch.manual_seed(20261214)
    ck0,ck1=[torch.load(f,map_location='cpu',weights_only=True) for f in (before,after)]
    cfg=ck0['config']
    assert cfg['model']==ck1['config']['model']
    models=[]
    for ck in (ck0,ck1):
        net=PolicyValueNet(StateEncoder(),cfg['model']).eval()
        net.load_state_dict(ck['model'])
        models.append(net)
    actors=[Actor(981900+i,cfg) for i in range(16)]
    plan=dict(floors=[20],weights=[1])
    states=[a.reset(plan)['state'] for a in actors]
    lengths=[];exact=[];sample=[];stages=[]
    for _ in range(256):
        lengths.extend(map(token_count,states))
        stages.extend(a.obs['rent_paid'] for a in actors)
        b=tensor_batch(actors[0].encoder,states,'cpu',compact_actions=True)
        p,q=[net(b,compact_attributes=True)['logits'].log_softmax(-1) for net in models]
        exact.extend((p.exp()*(p-q)).sum(-1).tolist())
        i=torch.multinomial(p.exp(),1)
        lr=(q-p).gather(1,i).flatten()
        sample.extend((lr.exp()-1-lr).tolist())
        states=[a.step(s['action_labels'][k],plan)['state'] for a,s,k in zip(actors,states,i.flatten().tolist())]
    lengths,stages,exact,sample=map(np.asarray,(lengths,stages,exact,sample))
    print('versions',ck0['update'],ck1['update'],'samples',len(exact),'mean tokens',lengths.mean(),'exact KL',exact.mean(),'sample KL',sample.mean())
    size=cfg['minibatch_size'];budget=cfg['minibatch_token_budget']
    rng=np.random.default_rng(17)
    totals={}
    for repeat in range(100):
        raw=list(minibatches([],size,budget,rng,lengths))
        alt=balanced(lengths,raw,size,budget)
        for key,groups in [('original',raw),('balanced',alt)]:
            assert np.array_equal(np.sort(np.concatenate(groups)),np.arange(len(lengths)))
            for b in groups:
                assert len(b)<=size and len(b)*max(lengths[b])<=budget
                tail=len(b)<size
                totals.setdefault(key+('_partial' if tail else '_full'),[]).append([
                    len(b),lengths[b].mean(),stages[b].mean(),exact[b].mean(),sample[b].mean(),int(sample[b].mean()>.03),len(b)*max(lengths[b])])
    for k,rows in totals.items():
        z=np.asarray(rows)
        print(k,len(z),'mean N, tokens, rent, exact KL, sample KL, stop fraction, padded tokens:',z.mean(0).round(6).tolist(),
              'min N',int(z[:,0].min()),'sample KL p99',round(np.quantile(z[:,4],.99),6))
    for policy in ('original','balanced'):
        print(policy,'padding ratio',sum(row[-1] for name,rows in totals.items() if name.startswith(policy) for row in rows)/100/lengths.sum())


if __name__=='__main__':main(*sys.argv[1:])

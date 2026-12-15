"""Small independent advantage estimators. Fit on branch differences, never on winning moves alone."""
import tactical_bank as T
from tactical_fork import rows_in
import torch,random,json,pickle,time,math,argparse
from torch import nn
import numpy as np
from pathlib import Path
from collections import Counter,defaultdict
from copy import deepcopy
from itertools import groupby

# Each metric is separate, so the value of cash above rent cannot swamp survival.
def utility(x):
    return .9*min(1.,max(0.,x))+.1*min(1.,max(0.,(x-1.)/.5))

def dataset(root,bank,features,rollout,partial):
    p=root/rollout
    plan=json.loads((p/'plan.json').read_text())
    assert plan['bank']==features['bank'] and plan['horizon']==1
    if not partial:
        assert json.loads((p/'progress.json').read_text())['states']==len(plan['episodes'])
    reps=plan['reps'];groups=defaultdict(list)
    dropped=0
    for file in sorted(p.glob('fork-*.pkl')):
        start=int(file.stem[5:])
        seq=pickle.loads(file.read_bytes())
        for idx,records in groupby(seq,key=lambda x:x[0]):
            ep,key,ms=plan['episodes'][start+idx]
            r=bank[ep,key]
            if r['paid']>=12:dropped+=1;continue
            assert r['moves']==ms
            outcomes={}
            for _,j,t,h,n,remaining,rolls,terminal,v in records:
                assert len(h)==1 and (j,t) not in outcomes
                ok,cov,cash,spins=h[0]
                assert ok or terminal
                outcomes[j,t]=[ok,utility(cov),v,cov,remaining,rolls]
            ys=np.array([[outcomes[j,t] for t in reps] for j in range(len(ms))],dtype=float)
            x=features['features'][ep,key]
            assert len(x)==len(ms)-1 and np.isfinite(ys).all()
            groups[r['kind']].append((r,x,ys))
    print('Samples', {k:len(v) for k,v in groups.items()},'excluded combat',dropped)
    return groups

def part(ep):
    return ('test','valid','train','train','train','train')[ep%6]

class Expert(nn.Module):
    """Per-action improvement relative to spin or the best legal non-reroll option."""
    def __init__(self,n):
        super().__init__()
        self.register_buffer('mu',torch.zeros(n))
        self.register_buffer('std',torch.ones(n))
        self.mlp=nn.Sequential(nn.Linear(n,48),nn.LayerNorm(48),nn.SiLU(),nn.Dropout(.25),
                               nn.Linear(48,24),nn.SiLU(),nn.Linear(24,3))
    def forward(self,x):return self.mlp(((x-self.mu)/self.std).clamp(-4,4))

def flat(rows):
    x=np.concatenate([x for _,x,y in rows])
    dif=np.concatenate([(y[1:,:,:3]-y[:1,:,:3]).mean(1) for _,x,y in rows])
    w=np.concatenate([np.full(len(x),1./len(x)) for _,x,y in rows])
    return tuple(torch.tensor(t,dtype=torch.float32) for t in (x,dif,w))

def fit(train,valid,seed):
    torch.manual_seed(seed);np.random.seed(seed)
    x,y,w=flat(train);xv,yv,wv=flat(valid)
    net=Expert(x.shape[1]);net.mu.copy_(x.mean(0));net.std.copy_(x.std(0).clamp_min(.03))
    scale=y.std(0).clamp_min(.025)
    optim=torch.optim.AdamW(net.parameters(),lr=8e-4,weight_decay=.025)
    best=float('inf');epoch_best=0
    for epoch in range(1,31):
        net.train()
        for ids in torch.randperm(len(x)).split(96):
            # Paired regression on measured changes, not classifications of the noisiest maximum.
            loss=(((net(x[ids])-y[ids]/scale).square().mean(1))*w[ids]).sum()/w[ids].sum()
            optim.zero_grad(set_to_none=True);loss.backward();optim.step()
        net.eval()
        with torch.no_grad():
            mse=float((((net(xv)-yv/scale).square().mean(1))*wv).sum()/wv.sum())
        if mse<best:
            best=mse;epoch_best=epoch;state=deepcopy(net.state_dict())
        if epoch-epoch_best>=6:break
    net.load_state_dict(state)
    with torch.no_grad():
        net.mlp[-1].weight.mul_(scale[:,None]);net.mlp[-1].bias.mul_(scale)
    return net.eval(),epoch_best

def summarize(rows,choices):
    trials=[];logs=[];by_ep=defaultdict(list)
    for (r,x,y),j in zip(rows,choices,strict=True):
        b=r['base']
        # If the original policy initially declined to roll, it might spend
        # later in this rent. A commitment to reserve is a different option.
        ref=r.get('reference',y[b])
        use=ref if j<0 else y[j]
        d=(use-ref).mean(0)
        by_ep[r['ep']].append(d)
        trials.append([*use.mean(0),*d,int(j>=0 and (j!=b or 'reference' in r and b==0)),int((b if j<0 else j)>0)])
        logs.append(dict(ep=r['ep'],id=r['id'],band=r['band'],base=b,pick=int(j),names=r['names'],diff=d.tolist()))
    a=np.array(trials);avg=a.mean(0);n=len(rows)
    # Sandwich SE clustered by source game. Six futures from one root are not six games.
    k=len(by_ep)
    residuals=np.array([(np.array(ds)-avg[6:12]).sum(0) for ds in by_ep.values()])
    half=1.96*np.sqrt(np.sum(residuals**2,axis=0)*k/max(k-1,1))/n
    return dict(n=n,episodes=k,changed=int(a[:,12].sum()),spent=int(a[:,13].sum()),
                mean=avg[:6].tolist(),delta=avg[6:12].tolist(),half95=half.tolist()),logs

def test(rows,nets):
    x,y,w=flat(rows)
    with torch.no_grad():pred=torch.stack([m(x) for m in nets]).mean(0).numpy()
    off=0;rules=defaultdict(list);preds=[]
    for r,xx,ys in rows:
        p=np.vstack([np.zeros(3),pred[off:off+len(xx)]])
        off+=len(xx)
        original=-1 if 'reference' in r else r['base']
        rules['original'].append(original)
        rules['hold'].append(0)
        rules['use'].append(1)
        rules['survive'].append(int(p[:,0].argmax()))
        rules['cash'].append(int(p[:,1].argmax()))
        rules['continuation'].append(int(p[:,2].argmax()))
        q=p@np.array([.25,.25,.50])
        rules['joint'].append(int(q.argmax()))
        # Only propose a change when its predicted edge exceeds one point.
        rules['limited'].append(int(q.argmax()) if q.max()-q[r['base']]>.01 else original)
        preds.append(p.tolist())
    stats={};detail=[]
    for key,picks in rules.items():
        stats[key],logs=summarize(rows,picks)
        if key=='joint':
            for (r,_,_),it,p in zip(rows,logs,preds,strict=True):
                it.update(pred=p,paid=r['paid'],size=r['size'],moves=r['moves'])
                detail.append(it)
    subsets={}
    for band in sorted({r['band'] for r,x,y in rows}):
        idx=[i for i,(r,_,_) in enumerate(rows) if r['band']==band]
        subsets[band]={k:summarize([rows[i] for i in idx],[rules[k][i] for i in idx])[0] for k in ['original','hold','use','joint']}
    mse0=(y.square()*w[:,None]).sum(0)/w.sum()
    mse=((torch.from_numpy(pred)-y).square()*w[:,None]).sum(0)/w.sum()
    return dict(rules=stats,bands=subsets,mse=mse.tolist(),zero_mse=mse0.tolist()),detail

def experiment(name,rows,root,run,partial):
    stages={p:[d for d in rows if part(d[0]['ep'])==p] for p in ['train','valid','test']}
    assert all(stages.values())
    nets=[];epochs=[]
    for seed in [119,827,521]:
        net,epoch=fit(stages['train'],stages['valid'],seed);nets.append(net);epochs.append(epoch)
    split='valid' if partial else 'test'
    evaluation,detail=test(stages[split],nets)
    metrics=dict(split=split,n={p:len(v) for p,v in stages.items()},epochs=epochs,
                 parameters=sum(p.numel() for p in nets[0].parameters()),**evaluation)
    torch.save(dict(task=name,models=[m.state_dict() for m in nets],
               version=1,columns=['rent','utility','value'],source=json.loads((root/'bank.json').read_text())),
               run/(name+'.pt'))
    T.save(run/(name+'.json'),metrics);T.save(run/(name+'-cases.json'),detail)
    print(name,metrics['n'],'epochs',epochs,'MSE relative to zero',np.round(np.asarray(evaluation['mse'])/np.maximum(evaluation['zero_mse'],1e-9),3))
    for k,s in evaluation['rules'].items():
        print(k,s['changed'],'spend',s['spent'],'delta pp',np.round(np.array(s['delta'][:3])*100,3),'half',np.round(np.array(s['half95'][:3])*100,3))

def saving(root,bank,features):
    records=json.loads((root/'saving/records.json').read_text())
    prog=json.loads((root/'saving/progress.json').read_text())
    if prog['games']!=prog['total']:raise ValueError('Saving data not complete')
    rows=[]
    for x in records:
        key=x['ep'],x['id']
        r=dict(bank[key],moves=['reserve','now'],names=['reserve','now'])
        cols=('rent1','rent2','value','taken','post_roll','bank')
        ys=np.array([[[x[k][m] for m in cols]] for k in ['reserve','now']])
        r['reference']=np.array([[x['now' if r['base'] else 'decline'][m] for m in cols]])
        rows.append((r,features['features'][key],ys))
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=T.ROOT);p.add_argument('--shards',type=int,default=24)
    p.add_argument('--partial',action='store_true');p.add_argument('--saving',action='store_true')
    p.add_argument('--rollout',default='rent1')
    args=p.parse_args()
    torch.set_num_threads(1)
    root=args.root
    feats=pickle.loads((root/'features.pkl').read_bytes())
    assert feats['bank']==json.loads((root/'bank.json').read_text())
    bank={(r['ep'],r['id']):r for r in rows_in(root,args.shards)}
    groups={'reserve':saving(root,bank,feats)} if args.saving else dataset(root,bank,feats,args.rollout,args.partial)
    run=root/('pilot' if args.partial else 'experts');run.mkdir(exist_ok=True)
    for name,rows in groups.items():experiment(name,rows,root,run,args.partial)

if __name__=='__main__':main()

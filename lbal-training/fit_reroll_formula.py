"""Fit interpretable reroll advantage regressions. A whole game belongs to a single split."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'
from pathlib import Path
import json,hashlib
from collections import Counter
import numpy as np
from scipy.optimize import nnls
import reroll_formula as R

OUT=Path('runs/reroll-linear-v1')
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,d):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)

def fit(x,y,ep,reg,prior):
    """Ridge, non-negative directional effects, unpenalized intercept, one vote per game."""
    counts=Counter(ep)
    weights=np.array([1./counts[k] for k in ep])
    weights/=weights.sum()
    center=weights@x
    baseline=weights@y
    scale=np.sqrt(weights@((x-center)**2)).clip(.05)
    x1=(x-center)/scale
    if not prior:x1[:,0]=0
    a=np.vstack([np.sqrt(weights[:,None])*x1,np.eye(x1.shape[1])*np.sqrt(reg)])
    b=np.r_[np.sqrt(weights)*(y-baseline),np.zeros(x1.shape[1])]
    w=nnls(a,b)[0]/scale
    return dict(version=R.VERSION,fields=list(R.FIELDS),bias=float(baseline-center@w),weights=w.tolist(),
                ridge=reg,uses_policy_margin=prior)

def predict(model,x):
    return x@model['weights']+model['bias']

def report(eps,diff,orig,pred,y):
    idx=pred>0
    delta=idx.astype(int)-orig
    paired=diff*delta[:,None]
    by_game=np.array([paired[eps==e].mean(0) for e in np.unique(eps)])
    return dict(n=len(eps),games=len(by_game),edits=int((delta!=0).sum()),extra=int((delta==1).sum()),
                held=int((delta==-1).sum()),original_spend=float(orig.mean()),formula_spend=float(idx.mean()),
                proxy_change_pp=100*float(by_game[:,0].mean()),next_rent_change_pp=100*float(by_game[:,1].mean()),
                half95_pp=196*float(by_game[:,0].std(ddof=1))/np.sqrt(len(by_game)) if len(by_game)>1 else None,
                mse=float(np.mean((pred-y)**2)))

def main():
    path=OUT/'data.json'
    data=json.loads(path.read_text())
    assert data['formula']==digest(R.__file__) and data['fields']==list(R.FIELDS)
    rows=data['rows']
    x=np.array([r['x'] for r in rows],dtype=np.float64)
    outcomes=np.array([r['y'] for r in rows])
    assert outcomes.shape==(len(x),2,len(data['reps']),2) and np.isfinite(outcomes).all()
    diff=(outcomes[:,1]-outcomes[:,0]).mean(1)
    # Compare the probability of eventually winning *at the end of this rent*.
    # The payoff is zero on a failed rent. No future income or target identity in inputs.
    y=diff[:,0]
    orig=np.array([r['base'] for r in rows])
    ep=np.array([r['ep'] for r in rows])
    stock=np.array([r['stock'] for r in rows])
    band=np.array([r['band'] for r in rows])
    train,valid,test=ep%6>=2,ep%6==1,ep%6==0
    assert not any(set(ep[a])&set(ep[b]) for a,b in ((train,valid),(valid,test),(test,train)))
    assert np.isfinite(x).all() and np.all((x[:,0]>0)==orig)
    stats=dict(checkpoint=data['source']['checkpoint'],env=data['source']['env'],formula=data['formula'],
               dataset=digest(path),code=digest(__file__),reps=len(data['reps']),excluded=data['excluded'],
               groups={k:dict(decisions=int(m.sum()),games=len(set(ep[m])),stock_gt_one=int((m&(stock>1)).sum()))
                       for k,m in [('train',train),('valid',valid),('test',test)]},models={})
    print(stats['groups'])
    for key,prior in [('formula',False),('adjusted',True)]:
        trials=[]
        for reg in (.003,.01,.03,.1,.3,1.,3.,10.):
            model=fit(x[train],y[train],ep[train],reg,prior)
            err=(predict(model,x[valid])-y[valid])**2
            loss=float(np.mean([err[ep[valid]==e].mean() for e in set(ep[valid])]))
            trials.append((loss,model))
        loss,model=min(trials,key=lambda t:t[0])
        pred=predict(model,x)
        assert abs(pred[0]-R.score(model,x[0]))<1.e-9
        metrics={}
        for k,m in [('train',train),('valid',valid),('test',test),('one',test&(stock==1)),
                    ('multiple',test&(stock>1)),('post_rent',test&(band=='special'))]:
            if m.any():metrics[k]=report(ep[m],diff[m],orig[m],pred[m],y[m])
        stats['models'][key]=dict(params=model,metrics=metrics,valid_mse=loss,
                          grid=[(r['ridge'],v) for v,r in trials])
        print(key,model,metrics['test'],flush=True)
    write(OUT/'fit.json',stats)

if __name__=='__main__':main()

"""Estimate coefficients of individual samples in old mean-reduced batches."""
import sys,pickle
import numpy as np
from train import minibatches,StateEncoder,token_count


def audit(file):
    with open(file,'rb') as f:states=pickle.load(f)
    enc=StateEncoder()
    lengths=np.array([token_count(s) for s in states])
    size=np.array([np.count_nonzero(s['_arrays']['token_kinds']==enc.kinds['symbol']) for s in states])
    eligible=np.array([any(l.startswith('remove:') for l in s['action_labels']) for s in states])
    rng=np.random.default_rng(16)
    count=np.zeros(len(states));weights=count.copy()
    for _ in range(100):
        ix=rng.integers(len(states),size=16384)
        for ids in minibatches([],256,32768,rng,lengths[ix]):
            np.add.at(count,ix[ids],1)
            np.add.at(weights,ix[ids],256/len(ids))
    for band,mask in [('all',size>=0),('remove',eligible),('below20',eligible&(size<20)),('20to24',eligible&(size>=20)&(size<25)),('25plus',eligible&(size>=25)),('long',lengths>=128),('short',lengths<128)]:
        if not mask.any():continue
        print(band,int(mask.sum()),'mean tokens',round(lengths[mask].mean(),2),'coefficient vs full batch',round(weights[mask].sum()/count[mask].sum(),4))


if __name__=='__main__':audit(sys.argv[1])

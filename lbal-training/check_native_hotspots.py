"""Validate native features against frozen real observations; benchmark ABBA."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import time
import numpy as np
from training_workers import Actor,compact
from native_hotspots import encoder as native_encoder
from pure_encoding import StateEncoder


def equal(a,b):
    if isinstance(a,np.ndarray):
        assert a.dtype==b.dtype and a.shape==b.shape and np.array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b,(a,b)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--observations',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();obs=pickle.loads(args.observations.read_bytes())
    config=json.loads(args.config.read_text(encoding='utf8'));before=hashlib.sha256(pickle.dumps(obs)).hexdigest()
    python=StateEncoder();native=native_encoder()
    for e in [python,native]:
        e.relation_features=True;e.economic_features=True;e.array_only=True;e.direct_arrays=True
    for o in obs:equal(compact(python,o),compact(native,o))
    for o in obs[::32]:equal(python.encode(o),native.encode(o))
    assert hashlib.sha256(pickle.dumps(obs)).hexdigest()==before
    rows=[]
    for name,e in [('python',python),('native',native),('native',native),('python',python)]:
        started=time.perf_counter()
        for o in obs:compact(e,o)
        rows.append(dict(backend=name,seconds=time.perf_counter()-started))
    a=Actor(6731,dict(config,native_hotspots=False));b=Actor(6731,dict(config,native_hotspots=True))
    plan=dict(floors=[20],weights=[1]);ra=a.reset(plan);rb=b.reset(plan);equal(ra,rb)
    for step in range(512):
        label=ra['state']['action_labels'][step%len(ra['state']['action_labels'])]
        ra=a.step(label,plan);rb=b.step(label,plan);equal(ra,rb)
    # Check shared tensors and model outputs on a representative mixed batch.
    import torch
    from training_model import StateEncoder as ModelEncoder,PolicyValueNet,tensor_batch
    torch.set_num_threads(2);e=ModelEncoder();m=PolicyValueNet(e,config['model']).eval()
    x=tensor_batch(e,[compact(python,o) for o in obs[::128]],'cpu')
    y=tensor_batch(e,[compact(native,o) for o in obs[::128]],'cpu')
    assert all(torch.equal(v,y[k]) for k,v in x.items())
    with torch.no_grad():
        xx=m(x);yy=m(y)
        assert all(torch.equal(v,yy[k]) for k,v in xx.items())
    report=dict(observations=len(obs),trajectory_steps=512,bit_exact=True,observation_mutation=False,model_outputs_equal=True,abba=rows)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report),flush=True)


if __name__=='__main__':main()

import os,sys,json
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1';sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from training_workers import VectorActors
def equal(a,b):
    if isinstance(a,np.ndarray):assert np.array_equal(a,b);return
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b,(a,b)
if __name__=='__main__':
    from train import load_config
    cfg=load_config(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('configs')/'ppo_f20_toggle_portable.json')
    cfg.update(num_envs=8,workers=3,seed=818181)
    plan=dict(floors=[20],weights=[1]);steps=0
    for array in (True,False):
        cfg['array_only_ipc']=array
        a=VectorActors(dict(cfg,ready_worker_receive=False));b=VectorActors(dict(cfg,ready_worker_receive=True))
        try:
            ra=a.reset(plan);rb=b.reset(plan);equal(ra,rb)
            for i in range(64):
                labels=[r['state']['action_labels'] for r in ra]
                actions=[ls[(i+j)%len(ls)] for j,ls in enumerate(labels)]
                ra=a.step(actions,plan);rb=b.step(actions,plan);equal(ra,rb);steps+=8
        finally:a.close();b.close()
    print(json.dumps(dict(compared_environment_steps=steps,formats=['array_only','packed_tokens'],result='exact_match')))



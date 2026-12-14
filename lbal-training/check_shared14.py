import time,statistics,copy,os,sys,torch
from pathlib import Path
from training_workers import VectorActors
from check_worker_receive import equal
if __name__=='__main__':
 os.environ['PYTHONHASHSEED']='12014'
 path=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'training-artifacts/f20-depth5-unlocked-u8850-20261214/u8850.pt'
 c=torch.load(path,weights_only=True,map_location='cpu')['config']
 c.update(seed=18943,num_envs=64,workers=16,shared_ipc=False,native_hotspots=False)
 plan=dict(floors=[20],weights=[1])
 a=VectorActors(c);b=VectorActors(dict(c,shared_ipc=True))
 try:
  x=a.reset(plan);y=b.reset(plan);equal(x,y);prev=copy.deepcopy(y)
  original=y;times=[[],[]]
  for i in range(128):
   acts=[l[(17*i+j)%len(l)] for j,r in enumerate(x) for l in [r['state']['action_labels']]]
   for k in ([0,1] if i%2 else [1,0]):
    t=time.perf_counter()
    if k:y=b.step(acts,plan)
    else:x=a.step(acts,plan)
    times[k].append(time.perf_counter()-t)
   equal(x,y)
  equal(original,prev)
  print('8192 states identical, retained rows unchanged',[(sum(q),statistics.median(q)) for q in times],flush=True)
 finally:a.close();b.close()
 c.update(num_envs=3,workers=2)
 a=VectorActors(c);b=VectorActors(dict(c,shared_ipc=True,ipc_slot_bytes=8,ready_worker_receive=False))
 try:equal(a.reset(plan),b.reset(plan));print('oversize fallback OK')
 finally:a.close();b.close()

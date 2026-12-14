"""Compare low-priority CPU evaluation variants. Never writes to training runs."""
import os, json, time, hashlib, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import background_eval as bg

def test(job):
    path,offset,size,batch,compact=job
    model,enc,cfg=bg.load(path,hashlib.sha256(path.read_bytes()).hexdigest())
    import train
    from evaluation_selection import SelectionActor
    c=bg.cpu_eval_config(dict(cfg,background_eval_batch_size=batch,background_eval_compact=compact),offset,size)
    episodes={}; traces={}; orig=SelectionActor.step
    def record(actor,action,plan):
        trace=traces.setdefault(actor,[])
        trace.append(action)
        row=orig(actor,action,plan)
        if row['done']:
            e=row['episode']
            episodes[e['seed']]=(e['won'],len(trace),hashlib.sha256(repr(trace).encode()).hexdigest()[:16])
        return row
    SelectionActor.step=record
    try:
        start=time.perf_counter();cpu=time.process_time()
        result=train.evaluate(model,enc,c,'cpu')[0]
        return dict(batch=batch,compact=compact,offset=offset,n=size,wall=time.perf_counter()-start,cpu=time.process_time()-cpu,
                    wins=result['wins'],decisions=sum(e[1] for e in episodes.values()),episodes=episodes)
    finally:SelectionActor.step=orig

if __name__=='__main__':
    os.environ.update(PYTHONHASHSEED='12014',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    path=Path(sys.argv[1])
    variants=[(12,False),(12,True),(24,True),(24,False)]
    rows=[]
    with ProcessPoolExecutor(max_workers=4,initializer=bg.init) as pool:
        for offset in [0,25]:
            jobs=[pool.submit(test,(path,offset,25,b,k)) for b,k in variants]
            for job in as_completed(jobs):
                row=job.result()
                print({k:v for k,v in row.items() if k!='episodes'},flush=True)
                rows.append(row)
                Path('../eval-cpu-comparison.json').write_text(json.dumps(rows))
            ref=next(r['episodes'] for r in rows if r['offset']==offset and not r['compact'] and r['batch']==12)
            for r in rows[-4:]:
                assert set(ref)==set(r['episodes']) and len(ref)==25
                print('different traces',r['batch'],r['compact'],sum(ref[s]!=e for s,e in r['episodes'].items()),flush=True)
            variants.reverse()

"""ABBA fixed-trajectory sampling comparison; separate from live training."""
from pathlib import Path
import argparse,hashlib,json,time,statistics,copy
import numpy as np
import torch
from training_model import StateEncoder,PolicyValueNet,tensor_batch
from training_workers import VectorActors
from pure_relations import FEATURES,FINGERPRINT

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True,help='Pre-relation checkpoint; a zero adapter preserves its policy')
    parser.add_argument('--output',type=Path,default=Path('relation-benchmark.json'))
    parser.add_argument('--concurrent-training',action='store_true')
    args=parser.parse_args()
    blob=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if blob['config']['model'].get('relation_dim'):raise ValueError('Supply a pre-relation checkpoint for this feature-overhead comparison')
    c=copy.deepcopy(blob['config']);c['seed']=314159
    e=StateEncoder();torch.set_num_threads(2);device='cuda'
    models=[]
    for enabled in (False,True):
        cfg=dict(c['model'],**(dict(relation_dim=len(FEATURES),relation_sha256=FINGERPRINT) if enabled else {}))
        m=PolicyValueNet(e,cfg).to(device).eval();m.load_state_dict(blob['model'],strict=not enabled);models.append(m)
    report={'dimensions':len(FEATURES),'concurrent_training':args.concurrent_training,'trials':[]};plan={'floors':[20],'weights':[1]}
    for enabled in (False,True,True,False):
        cfg=copy.deepcopy(c)
        if enabled:cfg['model'].update(relation_dim=len(FEATURES),relation_sha256=FINGERPRINT)
        actors=VectorActors(cfg);rows=actors.reset(plan);timings=np.zeros(3);digest=hashlib.sha256()
        try:
            with torch.no_grad():
                for step in range(160):
                    t=time.perf_counter();b=tensor_batch(e,[r['state'] for r in rows],device);torch.cuda.synchronize();t1=time.perf_counter()
                    ids=models[enabled](b)['logits'].argmax(-1).cpu().tolist();t2=time.perf_counter()
                    labels=[r['state']['action_labels'][i] for r,i in zip(rows,ids)];rows=actors.step(labels,plan);t3=time.perf_counter()
                    digest.update(json.dumps([labels,[r['summary'] for r in rows],[r['episode'] for r in rows]],sort_keys=True).encode())
                    if step>=32:timings+=np.array([t1-t,t2-t1,t3-t2])
            row=dict(enabled=enabled,samples=4096,seconds=float(timings.sum()),samples_per_second=4096/timings.sum(),packing_seconds=timings[0],inference_seconds=timings[1],actors_seconds=timings[2],trajectory_sha256=digest.hexdigest())
            report['trials'].append(row);print(json.dumps(row),flush=True)
        finally:actors.close()
    assert len({r['trajectory_sha256'] for r in report['trials']})==1
    med=[statistics.median(r['samples_per_second'] for r in report['trials'] if r['enabled']==enabled) for enabled in (False,True)]
    report.update(baseline=med[0],relations=med[1],change_percent=100*(med[1]/med[0]-1))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


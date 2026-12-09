"""Frozen-policy sampler benchmark; same seeds/hash seed for backend comparisons."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')


def main():
    import argparse,hashlib,json,time
    from pathlib import Path
    import torch
    from training_workers import VectorActors
    from training_model import StateEncoder,PolicyValueNet,tensor_batch
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--native',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    config=json.loads(args.config.read_text(encoding='utf8'))
    config.update(native_hotspots=bool(args.native),seed=332211)
    torch.set_num_threads(config['cpu_threads']);torch.manual_seed(1234)
    encoder=StateEncoder();model=PolicyValueNet(encoder,config['model']).cuda().eval()
    blob=torch.load(args.checkpoint,map_location='cuda',weights_only=True);model.load_state_dict(blob['model']);del blob
    actors=VectorActors(config);plan=dict(floors=[20],weights=[1]);rows=actors.reset(plan)
    elapsed=packing=inference=actor_time=0.;episodes=0;trace=hashlib.sha256()
    try:
        for t in range(128+256):
            start=time.perf_counter();states=[r['state'] for r in rows]
            batch=tensor_batch(encoder,states,'cuda');packed=time.perf_counter()
            with torch.no_grad():
                output=model(batch);indices=torch.distributions.Categorical(logits=output['logits']).sample().cpu().tolist()
            inferred=time.perf_counter();labels=[s['action_labels'][i] for s,i in zip(states,indices)]
            rows=actors.step(labels,plan);ended=time.perf_counter()
            if t>=128:
                elapsed+=ended-start;packing+=packed-start;inference+=inferred-packed;actor_time+=ended-inferred
                episodes+=sum(r['done'] for r in rows)
                trace.update(json.dumps([labels,[(r['summary'],r['episode'],r['rewards'].tolist()) for r in rows]],sort_keys=True).encode())
    finally:actors.close()
    result=dict(native=bool(args.native),samples=256*config['num_envs'],seconds=elapsed,packing_seconds=packing,
                inference_seconds=inference,actor_seconds=actor_time,decisions_per_second=256*config['num_envs']/elapsed,
                completed_episodes=episodes,trace_sha256=trace.hexdigest(),hash_seed=os.environ.get('PYTHONHASHSEED'))
    args.output.write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result),flush=True)


if __name__=='__main__':main()

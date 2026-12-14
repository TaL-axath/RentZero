"""Isolated inference A/B on fixed real observations, including wide board decisions."""
from pathlib import Path
import argparse,json,time,pickle,os
import torch,numpy as np
from training_model import PolicyValueNet,StateEncoder,tensor_batch
from train import load_config
from training_workers import VectorActors
from training_rollout import collect
from async_rollout import preflight_kl
from importlib.util import spec_from_file_location,module_from_spec
def main():
    os.environ['PYTHONHASHSEED']='12014'
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('states',type=Path,help='Trusted local rollout pickle')
    parser.add_argument('reference',type=Path,help='Previous training_rollout.py to compare')
    args=parser.parse_args()
    b=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    c=dict(b['config'],native_hotspots=False)
    enc=StateEncoder();model=PolicyValueNet(enc,c['model']).cuda().eval();model.load_state_dict(b['model'])
    with args.states.open('rb') as f:states=pickle.load(f)
    if isinstance(states,dict):states=states['states']
    chunks=[states[i:i+64] for i in range(0,len(states),256)]
    def run(half,compact,order):
        outputs=[];elapsed=[]
        with torch.no_grad():
            for i in order:
                packed=tensor_batch(enc,chunks[i],'cuda',compact_actions=compact)
                torch.cuda.synchronize();start=time.perf_counter()
                out=model(packed,encoder_dtype=torch.float16 if half else None,compact_attributes=compact)
                probs=out['logits'].log_softmax(-1).cpu()
                elapsed.append(time.perf_counter()-start)
                outputs.append((probs,out['values'].cpu()))
        return outputs,sum(elapsed)*1000/len(elapsed)
    for h,k in [(False,False),(True,True),(True,False)]:run(h,k,range(4))
    ref,t=run(False,False,range(len(chunks)))
    print('reference_ms',t,flush=True)
    results=[]
    for h,k in [(True,True),(True,False),(False,True)]:
        y,ms=run(h,k,range(len(chunks)))
        kl=torch.cat([(a.exp()*(a-x)).sum(1) for (a,_),(x,_) in zip(ref,y)])
        agree=torch.cat([a.argmax(1)==x.argmax(1) for (a,_),(x,_) in zip(ref,y)])
        mae=torch.cat([(a-x).abs() for (_,a),(_,x) in zip(ref,y)]).mean()
        row=dict(half=h,compact=k,ms=ms,kl=kl.mean().item(),match=agree.float().mean().item(),mae=mae.item())
        print(row,flush=True);results.append(row)
    del states,chunks
    cfg=dict(c,num_envs=64,workers=16,rollout_steps=80,shared_ipc=True,seed=4111)
    spec=spec_from_file_location('old',args.reference)
    old=module_from_spec(spec);spec.loader.exec_module(old)
    plan=dict(floors=[20],weights=[1])
    records=[]
    for func,half,compact in [(old.collect,False,False),(collect,False,False),(collect,True,True)]:
        cfg.update(sampler_fp16=half,sampler_compact=compact)
        actors=VectorActors(cfg)
        try:
            d,_=func(cfg,model,enc,torch.device('cuda'),actors,actors.reset(plan),plan,.004,torch.Generator(device='cuda').manual_seed(143),lambda t:None)
            d['behavior_version']=100
            entry=preflight_kl(model,enc,torch.device('cuda'),d,cfg)
            assert np.isfinite(entry) and entry<.0001
            if func==old.collect:
                baseline={k:d[k] for k in ['action_rows','logps','value_rows','toggle_enable_choices','toggle_probability_sum','last_values']}
            elif not half:
                for k,v in baseline.items():np.testing.assert_allclose(d[k],v,rtol=1e-6,atol=1e-6)
            record=dict(half=half,compact=compact,entry=entry,seconds=d['collection_seconds'],inference=d['inference_seconds'],actor=d['actor_seconds'])
            print(record,flush=True);records.append(record)
            del d
        finally:actors.close()
    Path('../sampler-check.json').write_text(json.dumps(dict(update=b['update'],reference_ms=t,results=results,rollouts=records),indent=2))
if __name__=='__main__':main()

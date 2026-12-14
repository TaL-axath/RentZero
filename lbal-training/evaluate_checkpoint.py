"""Fresh-seed evaluation; never uses this result for automatic checkpoint selection."""
import argparse
import json
from pathlib import Path
import torch
from train import evaluate,atomic_json,timestamp
from training_model import StateEncoder,PolicyValueNet

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--episodes',type=int,default=1000);p.add_argument('--floors',type=int,nargs='+',default=[20]);p.add_argument('--seed-base',type=int,default=1900000000);p.add_argument('--output',type=Path);args=p.parse_args()
    if args.episodes<1 or any(not 1<=floor<=20 for floor in args.floors):p.error('Invalid evaluation dimensions')
    encoder=StateEncoder();blob=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if blob['schema_sha256']!=encoder.fingerprint:raise ValueError('Encoder schema mismatch')
    config=dict(blob['config'],eval_episodes_per_floor=args.episodes,eval_floors=args.floors,eval_seed_base=args.seed_base,eval_environment_seed_offset=2_000_000_000)
    if not Path(__file__).with_name('native-hotspots-manifest.json').exists():
        config['native_hotspots']=False
    if config['device']=='cuda' and not torch.cuda.is_available():
        config['device']='cpu'
    device=torch.device(config['device']);torch.set_num_threads(config['cpu_threads']);model=PolicyValueNet(encoder,config['model']).to(device);model.load_state_dict(blob['model'])
    reports=evaluate(model,encoder,config,device)
    result=dict(type='fresh_evaluation',time=timestamp(),checkpoint=str(args.checkpoint.resolve()),update=blob['update'],evaluation=reports,used_for_checkpoint_selection=False)
    output=args.output or args.checkpoint.parent/'fresh-evaluation.json';atomic_json(output,result);print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

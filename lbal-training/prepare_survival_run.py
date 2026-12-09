"""Prepare a separate long-horizon experiment from an explicitly chosen checkpoint."""
import argparse,hashlib,json
from pathlib import Path
import torch
from migrate_survival import migrate_blob


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--pool',type=Path,required=True,help='Curriculum metadata JSON')
    p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    if args.run.exists():raise ValueError('Refusing to overwrite a run')
    source=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    blob=migrate_blob(source);cfg=blob['config'];start=source['update']
    pool=json.loads(args.pool.read_text(encoding='utf8'))
    assert hashlib.sha256(Path(pool['path']).read_bytes()).hexdigest()==pool['sha256']
    cfg.update(name=args.run.name,purpose='training',updates=start+1000,
        num_envs=32,workers=6,rollout_steps=256,cpu_threads=2,
        learning_rate=2e-5,final_learning_rate=2e-5,gamma=1.,gae_lambda=.99,
        eval_updates=list(range(start+100,start+1001,100)),eval_episodes_per_floor=500,
        eval_batch_size=16,checkpoint_every=10,save_eval_checkpoints=True,
        state_curriculum=dict(probability=.25,path=pool['path'],sha256=pool['sha256'],bucket_weights=pool['bucket_weights']),
        survival_aux_coefficient=.05,release_cached_host_states=True,
        native_hotspots=True,rollout_tensor_cache=True,rollout_cache_max_mb=1024,
        rollout_cache_reclaim_memory=True,disable_item_toggles=True,
        rent_weight=0.,boss_weight=0.,shaping_hold_updates=0,shaping_zero_update=1,
        entropy_schedule=[dict(from_update=1,coefficient=.012),dict(from_update=start+301,coefficient=.008)],
        environment_seed_offset=15_000_000_000,state_pool_note='cash-stratified reachable states, not proven criticality')
    cfg['survival_experiment']=dict(source_update=start,source_checkpoint=str(args.checkpoint),
        source_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        changes='25% state resets; survival auxiliary .05; temporary entropy .012; lower concurrency; same policy outputs')
    args.run.mkdir(parents=True)
    torch.save(blob,args.run/'initial.pt')
    (args.run/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    print(json.dumps(dict(run=str(args.run),source_update=start,updates=cfg['updates'],curriculum_states=pool['states'])))


if __name__=='__main__':main()

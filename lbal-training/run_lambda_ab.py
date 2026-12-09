"""Matched 100-update GAE comparison; sequential subprocesses release CUDA memory."""
import os,sys,json,shutil,subprocess,hashlib,time
from pathlib import Path

def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2),encoding='utf8');tmp.replace(path)

def main():
    root=Path(sys.argv[1]);mode=sys.argv[2] if len(sys.argv)>2 else 'driver'
    run=root/'runs/ppo-f20-toggle-gate-20261208'
    experiment=root/'runs/lambda-ab-20261209';experiment.mkdir(exist_ok=True)
    if mode in ('097','099','resume'):
        from train import train
        if mode=='resume':
            status=json.loads((run/'status.json').read_text())
            assert status['state']=='stopped' and not status.get('stop_reason')
            marker=run/'STOP_AFTER_UPDATE'
            assert marker.read_text().strip()=='lambda-ab-20261209'
            marker.unlink();train(json.loads((run/'config.json').read_text()),run,run/'latest.pt');return
        cfg=json.loads((experiment/f'config-{mode}.json').read_text())
        target=root/f'runs/ppo-f20-lambda{mode}-ab-20261209'
        train(cfg,target,experiment/'source.pt');return
    assert mode=='driver'
    try:
        deadline=time.monotonic()+600
        while json.loads((run/'status.json').read_text())['state']!='stopped':
            if time.monotonic()>deadline:raise TimeoutError('Main run did not checkpoint')
            time.sleep(3)
        status=json.loads((run/'status.json').read_text());assert not status.get('stop_reason')
        import torch
        assert not (experiment/'source.pt').exists(),'Experiment already initialized'
        shutil.copyfile(run/'best.pt',experiment/'source.pt')
        source=torch.load(experiment/'source.pt',map_location='cpu',weights_only=True)
        start=source['update'];cfg=json.loads((run/'config.json').read_text())
        assert source['config']['model']==cfg['model']
        manifest=dict(source_update=start,source_score=source['best_score'],source_sha256=hashlib.sha256((experiment/'source.pt').read_bytes()).hexdigest(),updates_per_arm=100,environment_steps_per_arm=100*cfg['num_envs']*cfg['rollout_steps'],seed=cfg['seed'],state='initializing')
        del source
        for arm,lam in [('097',.97),('099',.99)]:
            target=root/f'runs/ppo-f20-lambda{arm}-ab-20261209';target.mkdir(exist_ok=False)
            c=dict(cfg,gae_lambda=lam,updates=start+100,eval_updates=[start+50,start+100])
            write(experiment/f'config-{arm}.json',c)
            shutil.copyfile(experiment/'source.pt',target/'best.pt')
            audit=run/f'symbol-selection-u{start}-f20.json'
            if audit.exists():shutil.copyfile(audit,target/audit.name)
        a=json.loads((experiment/'config-097.json').read_text());b=json.loads((experiment/'config-099.json').read_text())
        assert [k for k in a if a[k]!=b[k]]==['gae_lambda']
        write(experiment/'manifest.json',manifest)
        for arm in ('097','099'):
            manifest.update(state='running',arm=arm);write(experiment/'manifest.json',manifest)
            with (experiment/f'stdout-{arm}.log').open('w') as out,(experiment/f'stderr-{arm}.log').open('w') as err:
                subprocess.run([sys.executable,'-u',__file__,str(root),arm],stdout=out,stderr=err,check=True)
            arm_status=json.loads((root/f'runs/ppo-f20-lambda{arm}-ab-20261209/status.json').read_text())
            if arm_status['state']!='completed' and arm_status.get('stop_reason')!='evaluation_regression':raise RuntimeError(arm_status)
        summary={}
        for arm in ('097','099'):
            rows=[json.loads(l) for l in (root/f'runs/ppo-f20-lambda{arm}-ab-20261209/metrics.jsonl').read_text().splitlines()]
            summary[arm]=[]
            for r in rows:
                if r['type']!='eval':continue
                selected={x['symbol']:{k:x[k] for k in ('offered','picked','pick_rate')} for group in r['symbol_selection']['by_rarity'].values() for x in group if x['symbol'] in ('coal','matryoshka_doll_1','midas_bomb','ore','golem')}
                summary[arm].append({**{k:r[k] for k in ('update','wins','episodes','win_rate','boss_entry_rate','boss_win_rate','rent_survival')},'selection':selected})
        write(experiment/'comparison.json',summary)
        manifest.update(state='comparison_complete_resuming_main');write(experiment/'manifest.json',manifest)
        with (experiment/'stdout-resume.log').open('w') as out,(experiment/'stderr-resume.log').open('w') as err:
            subprocess.run([sys.executable,'-u',__file__,str(root),'resume'],stdout=out,stderr=err,check=True)
        manifest.update(state='main_returned');write(experiment/'manifest.json',manifest)
    except BaseException as error:
        write(experiment/'driver-error.json',dict(error=repr(error)))
        raise

if __name__=='__main__':
    os.environ.setdefault('OMP_NUM_THREADS','1');sys.dont_write_bytecode=True
    main()

"""Build a training-only bank for randomized economic-pressure starts. No torch imports on restore."""
import hashlib, json, pickle, random, statistics
from collections import Counter
from itertools import groupby
from pathlib import Path

HERE=Path(__file__).resolve().parent
ORIGINAL='f20-stable-u10200-20261215'
RUN='f20-pressure-u10983-20261215'
BANK=HERE/'runs'/'tactical-10200-v1'
OUT=HERE/'runs'/RUN
PARENT=HERE/'runs'/ORIGINAL/'paused-u10983.pt'
CONFIG=HERE/'configs'/'ppo_f20_pressure.json'
ATTRS=('game_seed','action_count','rerolls','removals','boss_seen','item_toggles','item_uses','control_toggles')

def restore_pressure(actor,row,reseed=True):
    # Row inputs are generated locally. The enclosing pool is verified by load_pool.
    env,attrs=pickle.loads(row['pressure_state'])
    if set(attrs)!=set(ATTRS) or env.run.rng is not env.run.boss.rng:
        raise ValueError('Invalid tactical snapshot')
    cash=actor.curriculum_rng.randint(row['lo'],row['hi']) if reseed else row['center']
    old=env.run.coins
    if not (1<=cash<old and env.run.floor==20 and env.run.rent_paid<12):
        raise ValueError('Invalid pressure state')
    actor.env=env
    for key in ATTRS:setattr(actor,key,attrs[key])
    actor.future_seed=actor.curriculum_rng.randrange(2**63) if reseed else None
    if reseed:env.run.rng.seed(actor.future_seed)
    env.run.coins=cash
    o=actor.obs=env.observe()
    if o['terminal'] or o['phase']=='board_modify' or len(o['actions'])<2:
        raise ValueError('Invalid pressure decision')
    actor.episode_origin='curriculum'
    actor.start_rent_paid=o['rent_paid'];actor.start_spins=o['spins']
    actor.curriculum_bucket=row['bucket']
    actor.pressure_start=dict(ep=row['ep'],index=row['id'],cash=cash,original=old,kind=row['kind'])

def read(path):return json.loads(path.read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def root_rows():
    from exploration_states import environment_fingerprint
    plan=read(BANK/'rent1/plan.json')
    if plan['bank']!=read(BANK/'bank.json') or plan['bank']['env']!=environment_fingerprint():
        raise ValueError('Snapshot version mismatch')
    bank={(r['ep'],r['id']):r for file in sorted(BANK.glob('bank-*.pkl')) for r in pickle.loads(file.read_bytes())}
    if read(BANK/'rent1/progress.json')['states']!=len(bank):raise ValueError('Incomplete pilot')
    for f in sorted((BANK/'rent1').glob('fork-*.pkl')):
        start=int(f.stem[5:])
        for index,records in groupby(pickle.loads(f.read_bytes()),lambda row:row[0]):
            ep,key,moves=plan['episodes'][start+index]
            r=bank[ep,key]
            if not 3<=r['paid']<12 or r['left']<1:continue
            assert r['moves']==moves
            # Estimate the terminal margin only under the reference action.
            # No candidate labels or original outcomes are exposed to the model.
            h=[x[3][0] for x in records if x[1]==0]
            assert len(h)==len(plan['reps'])==6
            excess=round(statistics.median(x[2] if x[0] else x[2]-r['rent'] for x in h))
            if sum(x[0] for x in h)<5 or excess<.08*r['rent']:continue
            center=r['coins']-excess
            if center<1:continue
            # Span both sides of the estimated solvency boundary, without adding money.
            lo=max(1,center-round(r['rent']*.04));hi=min(r['coins']-1,center+round(r['rent']*.08))
            band='early' if r['paid']<6 else 'middle' if r['paid']<9 else 'late'
            yield r,dict(pressure_state=r['state'],ep=ep,id=key,kind=r['kind'],lo=lo,hi=hi,
                         center=center,bucket=r['kind']+'-'+band)

def prepare():
    import training_workers
    import exploration_states as E
    if (OUT/'metrics.jsonl').exists():raise ValueError('Existing run is immutable')
    rows=[entry for r,entry in root_rows() if r['ep']%6>=2]
    cnt=Counter(x['bucket'] for x in rows)
    assert len(cnt)==6 and len(rows)>500 and len({(x['ep'],x['id']) for x in rows})==len(rows)
    OUT.mkdir(exist_ok=True)
    pool=OUT/'pressure.pkl'
    raw=pickle.dumps(dict(version=E.VERSION,environment_sha256=E.environment_fingerprint(),states=rows),protocol=5)
    pool.write_bytes(raw)
    manifest=dict(sources=len(set(x['ep'] for x in rows)),states=len(rows),groups=cnt,sha256=sha(pool),
                  env=E.environment_fingerprint(),split='training games only (episode_id % 6 >= 2)',
                  interval='unmodified inventory, median baseline margin removed, jitter -4% to +8% of rent')
    (OUT/'pressure.json').write_text(json.dumps(manifest,indent=2))
    assert sha(PARENT)=='4af22df908401ef7c4c56a90876f809c3d72dc79708ed31067f4577afdcb254a'
    cfg=dict(extends='ppo_f20_stable_slope.json',name=RUN,experiment=dict(name='cash-v1',source_run=ORIGINAL,source_update=10983),
             parent_sha256=sha(PARENT),environment_seed_offset=83_000_000_000,
             state_curriculum=dict(mode='cash-v1',probability=.20,path=pool.relative_to(HERE).as_posix(),
                 sha256=manifest['sha256'],bucket_weights={k:1 for k in sorted(cnt)}))
    CONFIG.write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')
    print(manifest)

if __name__=='__main__':prepare()

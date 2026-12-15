"""Trusted local reset pools, including explicit cash perturbations. Never used in evaluation."""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import hashlib
import pickle

VERSION=1

def environment_fingerprint():
    root=Path(__file__).resolve().parents[1]/'lbal-env'
    h=hashlib.sha256()
    for p in sorted(root.glob('pure_*.py')):
        h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()

def tags(obs):
    """Coverage labels, never rewards or action preferences."""
    s=Counter(x['type'] for x in obs['symbols']);items={x['type'] for x in obs['items'] if not x.get('disabled')}
    families={
        'mining':({'miner','archaeologist','ore','big_ore','golem','mine'},{'mining_pick','x_ray_machine','cleaning_rag'}),
        'fruit':({'mrs_fruit','farmer','chef','pear','peach','strawberry','apple','watermelon'},{'fruit_basket','fruit_basket_essence'}),
        'comedy':({'comedian','dog','banana_peel'},{'dark_humor','quigley_the_wolf'}),
        'flowers':({'bee','rain','sun','flower'},{'rain_cloud','clear_sky'}),
        'suits':({'joker','card_shark','clubs','diamonds','hearts','spades'},{'fifth_ace','flush'}),
        'animals':({'beastmaster','moon','rabbit','cat','wolf'},{'lucky_cat','black_cat','birdhouse','nori_the_rabbit'}),
        'consumers':({'diver','pirate','dwarf','hooligan','eldritch_beast','toddler','monkey'},{'dwarven_anvil','shrine','grave_robber'}),
        'arrows':({'bronze_arrow','silver_arrow','golden_arrow'},{'quiver','protractor'}),
    }
    stage='early' if obs['rent_paid']<=4 else 'middle' if obs['rent_paid']<=8 else 'late'
    labels=[]
    for name,(syms,its) in families.items():
        # Require more than an isolated starter symbol, or an actual item lead.
        if sum(s[t] for t in syms)>=2 or items & its:labels.append(stage+':'+name)
    return labels or [stage+':other']

def snapshot(actor,bucket):
    return dict(env=deepcopy(actor.env),seed=actor.game_seed,action_count=actor.action_count,
                rerolls=actor.rerolls,removals=actor.removals,boss_seen=actor.boss_seen,
                bucket=bucket,prefix=list(getattr(actor,'prefix',[])))

@lru_cache(maxsize=4)
def load_pool(path,expected_sha):
    content=Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest()!=expected_sha:raise ValueError('Curriculum pool hash mismatch')
    pool=pickle.loads(content)  # only our trusted local artifact, pinned by SHA256
    if pool['version']!=VERSION or pool['environment_sha256']!=environment_fingerprint():
        raise ValueError('Curriculum environment/version mismatch')
    if not pool['states']:raise ValueError('Empty curriculum pool')
    buckets={}
    for row in pool['states']:buckets.setdefault(row['bucket'],[]).append(row)
    return buckets

def restore(actor,row,reseed=True):
    if 'prefix_state' in row:
        from mixed_curriculum import restore_prefix
        return restore_prefix(actor,row,reseed)
    if 'pressure_state' in row:
        from cash_curriculum import restore_pressure
        return restore_pressure(actor,row,reseed)
    actor.env=deepcopy(row['env'])
    if actor.env.run.boss.rng is not actor.env.run.rng:raise AssertionError('Shared environment RNG lost')
    future_seed=actor.curriculum_rng.randrange(2**63) if reseed else None
    if reseed:actor.env.run.rng.seed(future_seed)
    actor.game_seed=row['seed'];actor.action_count=row['action_count']
    actor.rerolls=row['rerolls'];actor.removals=row['removals'];actor.boss_seen=row['boss_seen']
    actor.obs=actor.env.observe()
    actor.episode_origin='curriculum';actor.start_rent_paid=actor.obs['rent_paid']
    actor.start_spins=actor.obs['spins'];actor.curriculum_bucket=row['bucket'];actor.future_seed=future_seed
    if actor.obs['terminal'] or actor.obs['floor']!=20 or len(actor.obs['actions'])<2:
        raise ValueError('Invalid curriculum decision boundary')

def maybe_restore(actor,plan):
    cfg=actor.config.get('state_curriculum')
    if not cfg or not cfg.get('probability'):return False
    if plan['floors']!=[20]:raise ValueError('Reachable-state curriculum requires F20')
    if actor.curriculum_rng.random()>=cfg['probability']:return False
    path=cfg['path']
    if cfg.get('mode') in ('cash-v1','mixed-v1'):
        path=Path(__file__).resolve().parent/path
    buckets=load_pool(path,cfg['sha256'])
    keys=sorted(buckets)
    weights=cfg.get('bucket_weights')
    if weights is not None:
        if set(weights)!=set(keys) or any(not isinstance(v,(int,float)) or not 0<v<float('inf') for v in weights.values()):
            raise ValueError('Invalid curriculum bucket weights')
        key=actor.curriculum_rng.choices(keys,weights=[weights[k] for k in keys])[0]
    else:key=actor.curriculum_rng.choice(keys)
    row=actor.curriculum_rng.choice(buckets[key])
    restore(actor,row)
    if 'prefix_state' in row:actor.prefix_labels=row['labels']
    return True

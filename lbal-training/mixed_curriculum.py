"""Restore legal mid-game prefixes and keep course statistics outside the observation."""
import pickle
from cash_curriculum import ATTRS

SHARES={'normal':.20,'history':.30,'explore':.20,'weak':.20,'cash':.10}

def restore_prefix(a,row,reseed=True):
    env,attrs=pickle.loads(row['prefix_state'])
    if set(attrs)!=set(ATTRS) or env.run.rng is not env.run.boss.rng:
        raise ValueError('Invalid prefix state')
    a.env=env
    vars(a).update(attrs)
    a.future_seed=a.curriculum_rng.randrange(2**63) if reseed else None
    if reseed:env.run.rng.seed(a.future_seed)
    o=a.obs=env.observe()
    if (o['terminal'] or o['floor']!=20 or o['phase'] in ('board_modify','rent_due')
        or not 1<=o['rent_paid']<=11 or len(o['actions'])<2
        or (o['coins'],o['rent_paid'],o['spins'],a.game_seed,a.action_count)!=
           (row['coins'],row['paid'],row['spins'],row['seed'],row['action'])):
        raise ValueError('Inconsistent mid-game state')
    a.episode_origin='curriculum'
    a.start_rent_paid=o['rent_paid'];a.start_spins=o['spins']
    a.curriculum_bucket=row['bucket']
    a.mixed_start={key:row[key] for key in ('source','prefix_kind','action','coins','left','coverage','net','solvency') if key in row}

def category(bucket):
    return bucket.partition(':')[0] if bucket else 'normal'

def breakdown(episodes,decisions):
    result={}
    for k in SHARES:
        cohort=[e for e in episodes if category(e.get('curriculum_bucket'))==k]
        n=len(cohort)
        result[k]=dict(games=n,decisions=decisions.get(k,0),
                       next_rent=sum(e['rent_paid']>e['start_rent_paid'] for e in cohort)/n if n else None,
                       won=sum(e['won'] for e in cohort)/n if n else None)
    return result

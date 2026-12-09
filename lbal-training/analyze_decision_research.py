"""Conservative paired diagnostics, not an automatic policy promotion test."""
import argparse, hashlib, json, math, pickle, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lbal-env'))


def wilson(wins, n, z=1.959963984540054):
    if not n: return None
    p=wins/n;den=1+z*z/n;center=(p+z*z/(2*n))/den
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0,center-radius),min(1,center+radius)]


def paired(candidate, baseline):
    """Exact one-sided paired sign/McNemar test on discordant binary results."""
    keys=sorted(candidate.keys() & baseline.keys())
    better=sum(candidate[k] and not baseline[k] for k in keys)
    worse=sum(baseline[k] and not candidate[k] for k in keys)
    d=better+worse
    p=sum(math.comb(d,k) for k in range(better,d+1))/2**d if d else 1.0
    return dict(n=len(keys),better=better,worse=worse,
                win_rate_delta=(better-worse)/len(keys) if keys else None,p_one_sided=p)


def holm(values):
    result=[1.]*len(values);previous=0.
    for rank,index in enumerate(sorted(range(len(values)),key=lambda i:values[i])):
        previous=max(previous,min(1.,values[index]*(len(values)-rank)))
        result[index]=previous
    return result


def summarize(pool, records, expected_replicates, replicate_start=0, selected=None):
    # A decision sampled under two categories remains one statistical state.
    canonical={};aliases={};labels=defaultdict(set);states=pool['states']
    for sid,row in enumerate(states):
        key=(row['seed'],row['action_count'])
        primary=canonical.setdefault(key,sid);aliases[sid]=primary
        labels[primary].add(row['category'])
        if primary!=sid:
            assert row['observation']==states[primary]['observation']
            assert row['actions']==states[primary]['actions']
    if selected is not None and any(sid not in aliases or aliases[sid]!=sid for sid in selected):
        raise ValueError('Confirmation IDs must be canonical unique state IDs')
    by_state=defaultdict(lambda:defaultdict(dict));seen=set()
    for record in records:
        sid=record['state_id'];action=record['action'];rep=record['replicate']
        if sid not in aliases: raise ValueError('Unknown state ID')
        if action not in states[sid]['actions']: raise ValueError('Illegal branch action')
        if record['future_seed']!=13_000_000_000+sid*100_000+rep: raise ValueError('Unexpected future seed')
        key=(sid,action,rep)
        if key in seen: raise ValueError('Duplicate branch result; do not double count replicates')
        seen.add(key)
        if aliases[sid]!=sid: continue
        by_state[sid][action][rep]=bool(record['won'])
    summaries=[];comparisons=[];incomplete=[]
    for sid in sorted(set(aliases.values())):
        if selected is not None and sid not in selected: continue
        row=states[sid];actions=by_state[sid]
        expected=set(range(replicate_start,replicate_start+expected_replicates))
        if any(not expected.issubset(actions[a]) for a in row['actions']):
            incomplete.append(sid);continue
        # Use precisely the prespecified first N; no optional-stopping label.
        actions={a:{k:v[k] for k in expected} for a,v in actions.items()}
        baseline=row['chosen_action'];rates={}
        for action,results in actions.items():
            wins=sum(results.values());rates[action]=dict(wins=wins,n=len(results),
                win_rate=wins/len(results),wilson95=wilson(wins,len(results)))
            if action!=baseline:
                comparison=dict(state_id=sid,action=action,baseline_action=baseline,
                                **paired(results,actions[baseline]))
                comparisons.append(comparison)
        best=max(row['actions'],key=lambda a:rates[a]['win_rate'])
        summaries.append(dict(state_id=sid,episode_id=row['episode_id'],
            categories=sorted(labels[sid]),sampling_bucket=row['bucket'],
            rent_paid=row['observation']['rent_paid'],coins=row['observation']['coins'],
            symbol_count=len(row['observation']['symbols']),baseline_action=baseline,
            empirical_best_action=best,rates=rates,
            exploratory_gap=rates[best]['win_rate']-rates[baseline]['win_rate']))
    for row,p in zip(comparisons,holm([x['p_one_sided'] for x in comparisons])):
        row['p_holm']=p
        row['screen_positive']=p<.05 and row['win_rate_delta']>0
    positives=[r for r in comparisons if r['screen_positive']]
    return dict(unique_states=len(set(aliases.values())),duplicate_states=len(states)-len(set(aliases.values())),
        complete_states=len(summaries),incomplete_state_ids=incomplete,comparisons=len(comparisons),
        represented_episodes=len({s['episode_id'] for s in summaries}),
        positive_screens=positives,
        all_actions_won_every_replicate=sum(all(x['wins']==x['n'] for x in s['rates'].values()) for s in summaries),
        states=summaries,paired_comparisons=comparisons,
        limitations=[
            'Selected cash/category-stratified states are not representative of all decisions.',
            'Empirical best and gap are selection-biased; not training labels.',
            'All wins in a small sample is not proof of 100% success.',
            'Holm controls the prespecified family only; fresh-seed confirmation required after adaptive selection.',
            'No pooled decision mean or independence claim across states from one episode.',
            'Greedy baseline continuation can undervalue unfamiliar builds; test exploration before rejecting them.',
            'Same future seed is paired, but action-dependent RNG consumption changes encounters.'
        ])


def main():
    p=argparse.ArgumentParser();p.add_argument('--pool',type=Path,required=True)
    p.add_argument('--replicates',type=int,default=16);p.add_argument('--partial',action='store_true')
    p.add_argument('--replicate-start',type=int,default=0);p.add_argument('--state-ids',type=Path)
    args=p.parse_args();root=args.pool
    if args.replicates<1 or args.replicate_start<0:raise ValueError('Invalid replicate range')
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf8'))
    if json.loads((root/'collection-status.json').read_text())['state']!='complete':
        raise ValueError('Collection state IDs are not yet stable')
    content=(root/'states.pkl').read_bytes()
    if hashlib.sha256(content).hexdigest()!=manifest['states_sha256']:raise ValueError('Untrusted state pool')
    pool=pickle.loads(content)
    records=[]
    suffix=f'-start{args.replicate_start}' if args.replicate_start else ''
    with (root/f'fork-{args.replicates}{suffix}.jsonl').open('rb') as f:
        for line in f:
            if not line.endswith(b'\n'):
                if args.partial:break
                raise ValueError('Incomplete output line')
            records.append(json.loads(line))
    selected=set(json.loads(args.state_ids.read_text(encoding='utf8'))) if args.state_ids else None
    if selected is not None and (not selected or any(type(sid)!=int or not 0<=sid<len(pool['states']) for sid in selected)):
        raise ValueError('Invalid selected state IDs')
    report=summarize(pool,records,args.replicates,args.replicate_start,selected)
    if report['incomplete_state_ids'] and not args.partial:raise ValueError('Forks incomplete')
    report.update(update=manifest['update'],checkpoint_sha256=manifest['checkpoint_sha256'],
                  replicates=args.replicates,replicate_start=args.replicate_start,partial=args.partial)
    path=root/f'analysis-{args.replicates}{suffix}.json';temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');temp.replace(path)
    print(json.dumps({k:report[k] for k in ('unique_states','complete_states','duplicate_states','comparisons','positive_screens')}))


if __name__=='__main__':main()

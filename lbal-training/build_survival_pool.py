"""Build a compact, reachable mid/late-game curriculum from diagnostic states."""
import argparse,hashlib,json,pickle,sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lbal-env'))
from exploration_states import environment_fingerprint


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    manifest=json.loads((args.source/'manifest.json').read_text(encoding='utf8'))
    raw=(args.source/'states.pkl').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==manifest['states_sha256']
    pool=pickle.loads(raw)
    assert pool['environment_sha256']==environment_fingerprint()
    seen=set();rows=[]
    for row in pool['states']:
        obs=row['observation'];key=(row['seed'],row['action_count'])
        if key in seen or obs['rent_paid']<5 or obs['terminal']:continue
        seen.add(key)
        clean={k:row[k] for k in ('env','seed','action_count','rerolls','removals','boss_seen')}
        # No policy preference or outcome label is fed into the curriculum.
        clean['bucket']=row['bucket'];rows.append(clean)
    if not rows:raise ValueError('No reachable middle/late states')
    result=dict(version=1,environment_sha256=environment_fingerprint(),states=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise ValueError('Output already exists')
    args.output.write_bytes(pickle.dumps(result,protocol=5))
    counts=Counter(r['bucket'] for r in rows)
    per_stratum=Counter(k.split(':')[-1] for k in counts)
    desired={'cash_low':.4,'cash_middle':.4,'cash_high':.2}
    totals={stage:sum(count**.5 for key,count in counts.items() if key.endswith(':'+stage)) for stage in desired}
    weights={k:desired[k.split(':')[-1]]*counts[k]**.5/totals[k.split(':')[-1]] for k in counts}
    report=dict(path=str(args.output),sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        states=len(rows),buckets=dict(counts),bucket_weights=weights,
        caveat='Cash strata are not measured difficulty; 25% is reset probability, not step fraction')
    args.output.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report))


if __name__=='__main__':main()

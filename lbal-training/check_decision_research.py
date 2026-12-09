"""Regression checks for trusted state snapshots and counterfactual isolation."""
import argparse, hashlib, json, pickle
from copy import deepcopy
from pathlib import Path
from decision_research import Actor, StateEncoder, environment_fingerprint, restore, snapshot


def main():
    p=argparse.ArgumentParser();p.add_argument('--pool',type=Path,required=True);args=p.parse_args()
    manifest=json.loads((args.pool/'manifest.json').read_text(encoding='utf8'))
    content=(args.pool/'states.pkl').read_bytes()
    assert hashlib.sha256(content).hexdigest()==manifest['states_sha256']
    pool=pickle.loads(content)
    assert pool['environment_sha256']==environment_fingerprint()
    config=dict(disable_item_toggles=True,max_episode_actions=10000)
    encoder=StateEncoder();checks=0
    for row in pool['states']:
        a=Actor(1,config);a.control_toggles=set();restore(a,row,reseed=False);a._filter_controls()
        assert a.obs==row['observation'];checks+=1
        assert a.env.run.rng is a.env.run.boss.rng
        before=pickle.dumps(row['env'],protocol=5)
        left=deepcopy(a.env);right=deepcopy(a.env)
        assert left.step(row['chosen_action'])==right.step(row['chosen_action']);checks+=1
        left.step(left.observe()['actions'][0]) if left.observe()['actions'] else None
        assert pickle.dumps(row['env'],protocol=5)==before;checks+=1
        encoded=encoder.encode(a.obs)
        a.env.run.rng.seed(987654321)
        assert encoder.encode(a.env.observe())['tokens']==encoded['tokens'];checks+=1
        assert len(row['actions'])==len(row['probabilities'])
        assert abs(sum(row['probabilities'])-1)<1e-5
    results=[json.loads(x) for x in (args.pool/'fork-2.jsonl').read_text().splitlines()]
    assert len({(r['state_id'],r['action'],r['replicate']) for r in results})==len(results)
    for r in results:
        assert r['action'] in pool['states'][r['state_id']]['actions']
        assert r['terminal_phase'] in ('won','game_over','executed')
        assert r['won']==(r['terminal_phase']=='won')
    print(json.dumps(dict(passed=checks+1,states=len(pool['states']),branches=len(results),
        checks=['exact_restore','same_rng_replay','branch_isolation','future_rng_not_encoded','legal_terminal_results'])))


if __name__=='__main__':main()

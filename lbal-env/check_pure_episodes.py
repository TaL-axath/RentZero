"""Public-action full episodes on every floor; synthetic wins are not winrates."""
import json
from pathlib import Path
from pure_env import PureDecisionEnv
from pure_logic import Symbol


def main():
    rows=[]
    for floor in range(1,21):
        for bossfight in (False,True):
            env=PureDecisionEnv()
            obs=env.reset(seed=floor, floor=floor, unlocked=True,bossfight=bossfight)
            # A deliberately strong initial fixture, then only public actions.
            # Income rather than a coin injection pays every rent and kills HP.
            env.run.inventory=[Symbol('coin',permanent_bonus=999) for _ in range(20)]
            obs=env.observe();paid=[];combat_seen=False
            for step in range(1500):
                if obs['terminal']:break
                combat_seen|=obs['boss']['active']
                action='skip' if 'skip' in obs['actions'] else obs['actions'][0]
                if action=='pay_rent':paid.append(obs['rent'])
                obs,reward,done,truncated,_=env.step(action,revision=obs['revision'])
                assert done==obs['terminal'] and not truncated
                assert reward==float(obs['won'])
            else:raise AssertionError(('unterminated',floor,bossfight))
            assert obs['won'] and obs['rent_paid']==12 and len(paid)==12
            assert combat_seen==bossfight
            if bossfight:assert obs['boss']['hp']==0
            try:env.step('spin')
            except ValueError:pass
            else:raise AssertionError('Terminal action accepted')
            rows.append(dict(floor=floor,bossfight=bossfight,scenario='synthetic_win',actions=step,spins=obs['spins'],rents=paid))
        # Natural starting inventory, no added income or symbols. A skip-only
        # trajectory must lose; validates the rent failure path on every floor.
        env=PureDecisionEnv();obs=env.reset(seed=floor,floor=floor,unlocked=True)
        for step in range(1000):
            if obs['terminal']:break
            action='skip' if 'skip' in obs['actions'] else obs['actions'][0]
            obs,reward,*_=env.step(action)
        else:raise AssertionError(('loss did not terminate',floor))
        assert obs['phase']=='game_over' and reward==0
        rows.append(dict(floor=floor,scenario='skip_only_loss',actions=step,spins=obs['spins']))
    report=dict(passed=len(rows),failed=0,episodes=rows,scope='Pure public-action integration; synthetic wins do not measure policy strength or native game winrate.')
    Path(__file__).with_name('pure-episodes-validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='episodes'}))


if __name__=='__main__':main()

"""Run scene-free episodes with a deliberately simple, untrained policy."""
import argparse
import json
import random
import time
from pure_env import PureDecisionEnv


def choose_action(obs, rng):
    actions=obs['actions']
    # Exercise the four decision families without reading environment RNG.
    if obs['phase']=='spin':
        duds=[f'remove:{i}' for i,s in enumerate(obs['symbols']) if s['type']=='dud']
        return next((a for a in duds if a in actions),'spin')
    if obs['phase']=='rent_due':return 'pay_rent'
    if 'reroll' in actions and rng.random()<0.1:return 'reroll'
    picks=[a for a in actions if a.startswith('pick:')]
    return rng.choice(picks) if picks else 'skip'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--floor',type=int,choices=range(1,21),default=1)
    p.add_argument('--unlocked',action='store_true',help='Enable essences and landlord combat')
    p.add_argument('--max-actions',type=int,default=10000)
    args=p.parse_args()
    if args.episodes<1 or args.max_actions<1:p.error('episodes and max-actions must be positive')
    started=time.perf_counter();episodes=[];total_actions=total_spins=0
    for index in range(args.episodes):
        seed=args.seed+index;policy_rng=random.Random(seed+1_000_000)
        env=PureDecisionEnv();obs=env.reset(seed=seed,floor=args.floor,unlocked=args.unlocked)
        actions=0
        while not obs['terminal'] and actions<args.max_actions:
            obs,*_=env.step(choose_action(obs,policy_rng),revision=obs['revision']);actions+=1
        total_actions+=actions;total_spins+=obs['spins']
        episodes.append(dict(seed=seed,phase=obs['phase'],won=obs['won'],truncated=not obs['terminal'],rent_paid=obs['rent_paid'],coins=obs['coins'],spins=obs['spins'],actions=actions))
    elapsed=time.perf_counter()-started
    print(json.dumps(dict(policy='untrained random picks, occasional rerolls, dud removal',floor=args.floor,unlocked=args.unlocked,episodes=episodes,seconds=elapsed,actions_per_second=total_actions/elapsed,spins_per_second=total_spins/elapsed,real_game_winrate_claim=False),indent=2))


if __name__=='__main__':main()

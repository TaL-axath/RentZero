"""Exact fast-path/reference comparisons, including storage ownership."""
import random,copy,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lbal-env'))
import numpy as np
from pure_encoding import StateEncoder
from training_arrays import state_arrays
from candidate_economics import candidate_features
from check_economics import observation,pick
from pure_items import CATALOG,Item
from pure_logic import Symbol
from pure_env import PureDecisionEnv

def main():
    rng=random.Random(17017);e=StateEncoder();count=0
    def check(obs):
        nonlocal count
        normal=e.encode(obs);direct=e.encode(obs,array_output=True)
        assert normal['action_labels']==direct['action_labels']
        assert normal['draft_distributions']==direct['draft_distributions']
        for k,v in state_arrays(normal).items():
            assert v.dtype==direct['_arrays'][k].dtype and np.array_equal(v,direct['_arrays'][k]),k
        before=copy.deepcopy(obs)
        old=candidate_features(obs,incremental=False);new=candidate_features(obs)
        assert all(np.array_equal(a,b) for a,b in zip(old,new))
        assert obs==before;count+=1
        return direct
    types=list(CATALOG['symbols'])
    for t in types:
        obs=observation([Symbol(t,permanent_bonus=2,permanent_multiplier=3),t,t,*rng.sample(types,8)],
                        ['dark_humor','fifth_ace','copycat'],fine_print=[dict(num=15,dynamic_icon='comedian')])
        check(obs);check(pick(obs,t));check(pick(obs,'oyster'))
    for t in CATALOG['items']:
        check(pick(observation(['cat','dog','comedian','oyster','pearl','amethyst','rabbit','wine','clubs','spades']),t,'items'))
    obs=observation(types*4);held=check(obs);saved={k:v.copy() for k,v in held['_arrays'].items()}
    check(observation(['coin']))
    assert all(np.array_equal(v,held['_arrays'][k]) for k,v in saved.items())
    board=observation(['coin']*20);board['phase']='board_modify'
    board['decision_context']['board']=[dict(position=i,inventory_index=i,symbol=s) for i,s in enumerate(board['symbols'])]
    board['actions']=['board_skip','swap:0:19','respin:3'];check(board)
    credit=pick(observation(['coin']),'pearl')
    credit['cards']=[dict(slot=i,type=types[i],selectable=True) for i in range(30)]
    credit['actions']=[f'pick:{i}' for i in range(30)]+['skip'];check(credit)
    env=PureDecisionEnv();obs=env.reset(seed=777,floor=20,unlocked=True)
    for _ in range(200):
        check(obs)
        if obs['terminal']:break
        actions=[a for a in obs['actions'] if not a.startswith('toggle:')]
        obs,*_=env.step(rng.choice(actions))
    print(f'PASS: {count} exact encoding/economic comparisons; all content, contracts, growth, board targets, 30 candidates, buffer growth and ownership')

if __name__=='__main__':main()

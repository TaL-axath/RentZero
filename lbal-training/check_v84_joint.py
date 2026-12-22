"""CPU smoke tests for the published policy, hybrid routing and continuation targets."""
import json

import numpy as np
import torch

from v84_joint import BUNDLE, Joint, kind, load, sha
from v84_rollout import Actor, compact, start, snapshot, fork, advance, features, targets
from v84_fit import aggregate, folds


def check():
    torch.set_num_threads(1)
    meta = json.loads(BUNDLE.with_name('metrics.json').read_bytes())
    assert sha(BUNDLE) == meta['sha256']
    blob = load(BUNDLE)
    policy = Joint(blob)
    assert 'opt' not in blob and blob['source_sha256'] == meta['source_sha256']
    assert kind(['spin','use:1','remove:2']) == 'mixed'
    assert kind(['pick:1','skip','reroll']) == 'menu'
    actor = Actor(1, dict(policy.config))
    state = start(actor, 130901)
    original = features(state, policy.encoder)
    frozen = snapshot(actor)
    assert not {'seed','outcome','chosen','_mentor'}.intersection(state)
    for seed in (10, 11):
        copy = fork(actor,frozen,seed)
        np.testing.assert_array_equal(original,features(copy,policy.encoder))
        assert copy['action_labels'] == state['action_labels']
    state = start(actor, 130901)
    seen = set()
    for _ in range(250):
        if state is None:
            break
        ix,_,scores,route = policy.decide([state],probabilities=True)[0]
        labels = state['action_labels']
        seen.add(route)
        assert len(scores) == len(labels) and abs(sum(scores)-1)<1e-5
        assert min(scores)>=0 and scores[ix]>0
        assert not any(a.startswith('toggle:') for a in labels)
        if route == 'control':
            assert labels[ix]=='spin' or labels[ix].startswith('remove:')
        state,_ = advance(actor,labels[ix])
    assert 'menu' in seen and 'control' in seen
    short = targets(11,dict(rent=11,boss=0,won=0),[2.]*5)
    long = targets(11,dict(rent=12,boss=1,won=1),[4.]*20)
    means,mask = aggregate(torch.tensor(np.stack([short,long])[None]))
    np.testing.assert_allclose(means.numpy()[0], [.5,0,0,.5,.5,1,3,4,4])
    assert mask.tolist()==[[True,False,False,True,True,True,True,True,True]]
    split = folds(40,60)
    assert torch.equal(split[:240],folds(4,60))
    for group in (split==0,split==1,split>=2):
        assert (torch.arange(len(split))[group]%5).unique().numel()==5
    assert int((split==0).sum())==int((split==1).sum())==240
    print('Passed CPU checks:',sorted(seen))


if __name__ == '__main__':
    check()

"""Real-environment checks for immutable behavior data and async lifecycle."""
import copy,json,time
from pathlib import Path
import numpy as np
import torch
from async_rollout import RolloutSampler,preflight_kl
from training_model import StateEncoder,PolicyValueNet
from training_workers import VectorActors
from train import gae,load_config

def main():
    torch.set_num_threads(2);torch.manual_seed(143)
    c=load_config(Path(__file__).resolve().parent/'configs/ppo_async_f20.json')
    c.update(native_hotspots=False,device='cpu',num_envs=4,workers=0,rollout_steps=16,seed=143,async_sampling=False)
    encoder=StateEncoder();model=PolicyValueNet(encoder,c['model']);plan={'floors':[20],'weights':[1]}
    actors1=VectorActors(c);actors2=VectorActors(c);s1=s2=None
    try:
        s1=RolloutSampler(c,model,encoder,'cpu',actors1,actors1.reset(plan))
        s2=RolloutSampler(dict(c,async_sampling=True,sampler_device='cpu'),model,encoder,'cpu',actors2,actors2.reset(plan))
        s1.submit(model,7,19,plan,.01);a=s1.get()
        snapshot=copy.deepcopy(model.state_dict());s2.submit(model,7,19,plan,.01)
        try:s2.submit(model,7,19,plan,.01);raise AssertionError('Second prefetch accepted')
        except RuntimeError as e:assert 'limit' in str(e)
        with torch.no_grad():
            for parameter in model.parameters():parameter.add_(.123)
        b=s2.get()
        assert np.array_equal(a['action_rows'],b['action_rows'])
        for name in ['logps','value_rows','reward_rows','done_rows','last_values']:np.testing.assert_allclose(a[name],b[name],rtol=0,atol=1e-6)
        for name,tensor in snapshot.items():assert torch.equal(s2.model.state_dict()[name],tensor),name
        assert b['behavior_version']==7 and b['behavior_optimizer_steps']==19
        model.load_state_dict(snapshot)
        kl=preflight_kl(model,encoder,'cpu',b,c);assert kl<1e-6,kl
        advantages,returns=gae(np.asarray(b['reward_rows']),np.asarray(b['value_rows']),np.asarray(b['done_rows']),b['last_values'],1.,.99)
        assert np.isfinite(advantages).all() and returns.shape==(16,4,3)
        # A clear likelihood mismatch must exceed the admission threshold.
        bad=copy.copy(b);bad['logps']=[v-1 for v in b['logps']]
        mismatch=preflight_kl(model,encoder,'cpu',bad,c);assert mismatch>.03
        # Begin another rollout and cancel without leaving a sampling thread alive.
        s2.submit(model,8,20,plan,.01);s2.close();assert not s2.pending
        # A sampler exception must reach the learner and close without rethrowing/hanging.
        original_step=actors2.step
        def broken_step(*args):raise RuntimeError('injected environment failure')
        actors2.step=broken_step
        s3=RolloutSampler(dict(c,async_sampling=True),model,encoder,'cpu',actors2,s2.observations)
        s3.submit(model,8,20,plan,.01)
        try:
            s3.get();raise AssertionError('Sampler failure was swallowed')
        except RuntimeError as error:assert 'injected' in str(error)
        finally:s3.close();actors2.step=original_step
        result=dict(passed=True,failure_propagated=True,samples=len(b['states']),sync_async_identical=True,learner_mutation_isolated=True,prefetch_bound_enforced=True,behavior_logp_kl=kl,mismatch_kl=mismatch,gae_finite=True,cancellation_clean=True)
        Path(__file__).with_name('async-correctness.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result))
    finally:
        if s1:s1.close()
        if s2:s2.close()
        actors1.close();actors2.close()
if __name__=='__main__':main()

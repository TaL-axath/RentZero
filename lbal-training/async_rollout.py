"""One outstanding rollout, immutable actor weights, no cross-thread RNG sharing.

The sampling thread owns all environment connections. Training never calls
actors.step/reset while it runs. GPU inference has its own CUDA stream; the
learner's weights are copied to immutable CPU tensors before optimization starts.
"""
from concurrent.futures import ThreadPoolExecutor,TimeoutError,CancelledError
from contextlib import nullcontext
from copy import deepcopy
import threading
import time
import numpy as np
import torch
from training_model import tensor_batch
from training_rollout import collect

class RolloutSampler:
    def __init__(self,config,model,encoder,device,actors,observations):
        self.config=config;self.asynchronous=bool(config.get('async_sampling',False))
        self.device=torch.device(config.get('sampler_device',str(device))) if self.asynchronous else torch.device(device)
        self.model=deepcopy(model).to(self.device).eval() if self.asynchronous else model
        self.encoder=deepcopy(encoder) if self.asynchronous else encoder
        self.actors=actors;self.observations=observations;self.future=None;self.ready=None
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='rentzero-sampler') if self.asynchronous else None
        self.cancel=threading.Event();self.progress_step=0;self.last_snapshot_seconds=0.;self.sync_progress=None
        self.generator=torch.Generator(device=self.device)
        if self.device==torch.device(device):
            self.generator.set_state(torch.cuda.get_rng_state(self.device) if self.device.type=='cuda' else torch.get_rng_state())
        else:self.generator.manual_seed(config['seed'])
        self.stream=torch.cuda.Stream(device=self.device) if self.asynchronous and self.device.type=='cuda' else None
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)

    @property
    def pending(self):return self.future is not None or self.ready is not None

    def _progress(self,step):
        if self.cancel.is_set():raise CancelledError('Sampler stopped at rollout boundary')
        self.progress_step=step
        if not self.asynchronous and self.sync_progress and step%16==0:self.sync_progress(step)

    def _run(self,weights,version,optimizer_steps,plan,entropy):
        scope=torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        with scope:
            if weights is not None:self.model.load_state_dict(weights)
            self._progress(0)
            batch,self.observations=collect(self.config,self.model,self.encoder,self.device,self.actors,self.observations,plan,entropy,self.generator,self._progress)
        batch.update(behavior_version=version,behavior_optimizer_steps=optimizer_steps)
        return batch

    def submit(self,model,version,optimizer_steps,plan,entropy):
        if self.pending:raise RuntimeError('Rollout prefetch limit is one batch')
        if self.cancel.is_set():raise RuntimeError('Sampler is closed')
        self.progress_step=0;started=time.perf_counter()
        # clone is required even for CPU learner weights: .cpu() can alias.
        weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()} if self.asynchronous else None
        self.last_snapshot_seconds=time.perf_counter()-started
        if self.asynchronous:
            self.future=self.executor.submit(self._run,weights,version,optimizer_steps,deepcopy(plan),entropy)
        else:self.ready=self._run(None,version,optimizer_steps,plan,entropy)

    def get(self,on_wait=lambda step:None):
        if self.ready is not None:
            batch=self.ready;self.ready=None;return batch
        if self.future is None:raise RuntimeError('No rollout submitted')
        while True:
            try:
                batch=self.future.result(timeout=1.)
                self.future=None;return batch
            except TimeoutError:
                if self.future.done():
                    self.cancel.set();self.future=None
                    raise  # do not swallow a worker TimeoutError
                on_wait(self.progress_step)
            except BaseException:
                self.cancel.set();self.future=None
                raise

    def close(self):
        self.cancel.set()
        try:
            if self.future is not None:
                try:self.future.result(timeout=30.)
                except CancelledError:pass
                except TimeoutError:
                    # Break an environment receive before joining the thread.
                    self.actors.close()
                    raise RuntimeError('Sampler shutdown timed out')
        finally:
            if self.executor:self.executor.shutdown(wait=True,cancel_futures=True)
            self.future=None;self.ready=None


def preflight_kl(model,encoder,device,batch,config):
    """Sample states for the entry guard, using the same KL mode as the learner."""
    states=batch['states'];n=len(states);limit=int(config.get('async_kl_samples',1024))
    if limit<=0:raise ValueError('async_kl_samples must be positive')
    indices=np.random.default_rng(config['seed']+batch['behavior_version']).choice(n,min(n,limit),replace=False)
    # Only reorder the fixed entry sample. No gradient or optimizer step here.
    from training_arrays import token_count
    indices=indices[np.argsort([token_count(states[i]) for i in indices])]
    compact=config.get('sampler_compact',False)
    actions=np.asarray(batch['action_rows']).reshape(-1);old=np.asarray(batch['logps']).reshape(-1)
    was_training=model.training;model.eval();total=0.;count=0
    try:
        with torch.no_grad():
            for start in range(0,len(indices),128):
                ix=indices[start:start+128];b=tensor_batch(encoder,[states[i] for i in ix],device,compact_actions=compact)
                distribution=torch.distributions.Categorical(logits=model(b,compact_attributes=True)['logits'] if compact else model(b)['logits'],validate_args=False)
                if config.get('exact_action_kl',False):
                    from logical_ppo import action_kl
                    kl=action_kl(torch.as_tensor(batch['old_policy'][ix],device=device),distribution.logits,b['action_mask'])
                else:
                    new=distribution.log_prob(torch.as_tensor(actions[ix],device=device))
                    log_ratio=new-torch.as_tensor(old[ix],device=device)
                    kl=log_ratio.exp()-1-log_ratio
                total=total+kl.sum();count+=len(ix)
    finally:model.train(was_training)
    result=float(total)/max(1,count)
    if not np.isfinite(result):raise FloatingPointError('Non-finite async policy likelihood ratio')
    return result

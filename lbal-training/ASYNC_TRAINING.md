# Bounded GPU asynchronous PPO

Use `configs/ppo_async_f20.json` for the deployed control-aware model. The sampler
owns the environment workers and a separate frozen policy on its own CUDA stream.
Only one future rollout is allowed. All actions and bootstrap values in a rollout
use the same snapshot. At admission, a sampled behavior-to-learner KL check rejects
excessively stale data. The original per-minibatch PPO KL early stop is retained.
This is bounded-lag PPO, not exactly on-policy PPO; there is no V-trace correction.

`async_sampling` defaults to false. To enable it, set `async_sampling: true`,
`sampler_device: "cuda"`, and `async_kl_samples: 1024`. The default admission limit
is `target_kl * kl_stop_multiplier`. Never infer learning time by subtracting
collection time from update time: they overlap. Inspect `learning_seconds`,
`rollout_wait_seconds`, `policy_lag`, `optimizer_lag`, `entry_kl`, discarded samples,
and actual optimizer steps alongside end-to-end throughput.

## Resume the published model

From `lbal-training`:

```powershell
python build_native_hotspots.py
python train.py --config ../training-artifacts/f20-async-20261210/config.json --run f20-async-resumed --resume ../training-artifacts/f20-async-20261210/best.pt
python dashboard.py --port 8773
```

The checkpoint includes Adam state. Resume starts fresh environment episodes;
prefetched batches are not saved. If native extensions cannot be built, copy the
config and set `native_hotspots` to false. Do not reuse compiled binaries from a
different Python/NumPy ABI. Worker counts, CUDA device and affinity can be adjusted
for the target machine; the published config records the actual training setup.

The model includes item-control scope pruning, conservative toggle/board gates,
state-aware toggle masking, and separate item-control entropy. These dependencies
are required to load the checkpoint faithfully. Pure economic positive essences
remain enabled. No deployed game-client model is changed by this commit.

Remote survival auxiliary heads, curriculum bucket weights, host-state release,
Windows native ABI fixes, and evaluation-checkpoint saving remain available.
They are optional and are not enabled by this checkpoint's config.

The experimental repeated representative-KL guard was reverted. It is not part
of this release. Training resumed from pre-experiment update 4319 with its model
and optimizer; rejected experiment updates are excluded from published metrics.

## Validation

`python check_async_rollout.py` uses real CPU environments to verify frozen-policy
isolation, rollout equivalence, queue bounds, behavior likelihoods, GAE, shutdown,
and error propagation without requiring native extensions. Control tests and
checkpoint/model/optimizer compatibility are validated separately. Short-run
speed measurements are not a claim of improved sample efficiency or win rate.

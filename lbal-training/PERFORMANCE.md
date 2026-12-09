# Immutable rollout array cache

`training_arrays.state_arrays` constructs contiguous arrays once per compact actor observation. `training_workers.compact` stores them in `_arrays`, and `pack_rows` reuses the same numeric arrays for IPC. `numpy_batch` fills padded tensors by block copies and reuses the cache in subsequent PPO epochs. Plain encoder records retain a fresh-array compatibility path.

Compact states are immutable snapshots. Consumers modifying token/action contents must invalidate `_arrays` or re-encode. The cache lives only as long as its rollout state; it does not retain previous rollouts. Pickle round trips preserve numeric data, metadata and sharing. No feature schema, model state dictionary, precision or action legality changes are required.

Candidate relations also reuse static target sets/payout tables and per-observation relation totals. Persistent state is only copied for spend callbacks that can consume an essence; the callbacks and outputs are unchanged.

2026-12-08 paired ABBA benchmark on RTX 4060 Ti, 32 envs/4 workers, fixed relation checkpoint 2625, same F20 trajectories, concurrent live training: sampling 798.6 → 897.2 decisions/s (+12.34%), sampling batch preparation 0.981 → 0.347 seconds per 4096 decisions. Fixed-batch forward/backward plus packing decreased 9.57%; this is not a full PPO-cycle estimate. Input array bytes and trajectory digests matched across all four trials. Existing training and relation checks plus 3 actual PPO smoke updates passed.

Deployed after completed update 2662 in `f20-relations-001`, retaining optimizer/config/checkpoint and restarting episodes through the normal resume path. Logs identify this path as `cached_state_arrays_v2`.

## CUDA reserve check for 256-step rollouts

The driver free-memory query excludes unused memory held by PyTorch's allocator.
Large rollouts could therefore use the cache for the first update, then fall back
permanently even though unused allocator blocks could be released. On a failed
reserve check, `RolloutCache` now calls `empty_cache()` once and rechecks actual
driver free memory. It still enforces the configured cap and 1 GiB reserve;
reclaiming unused blocks does not discard live tensors. There is no unconditional
per-update flush. `rollout_cache_reclaim_memory=false` preserves the old gate for
benchmarking; `rollout_cache_memory_reclaimed` records whether a retry occurred.

Run `python check_cache_memory.py --config <training-config.json>` to verify the
reclaim and fallback branches, configured cap, mixed entropy-target alignment,
and exact cached/uncached model outputs and gradients on CUDA.

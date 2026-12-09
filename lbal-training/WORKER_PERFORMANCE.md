# Worker collection and Windows scheduling

`VectorActors` receives ready pipes first, then restores the original worker and
environment order before returning rows. This drains completed sends without
waiting for lower-index workers. The rollout remains synchronous and on-policy;
network, rewards, action masks and checkpoint formats are unchanged. Set
`ready_worker_receive: false` to restore ordered receive for comparisons.

Run `python lbal-training/check_worker_receive.py [config.json]` to compare all
state arrays, rewards, episode summaries and terminal flags over 1,024 environment
steps with both array-only and packed-token IPC. Uneven groups (8 environments,
3 workers) verify that output remains in environment order.

On this i5-13400F Windows host, December 9 measurements showed load concentrated
on CPU 12–15 despite other CPUs being mostly idle. Restricting this run to CPU
0–11 reduced actor wall time substantially. This is a machine-specific setting:
the portable configuration intentionally retains `cpu_affinity: null`.

64 environments, 160 steps per measurement, first 32 excluded:

| CPUs | Workers | Receive | Actor ms/batch | Max prior send ms |
|---|---:|---|---:|---:|
| 0–15 | 12 | Ordered | 191.3 | 69.7 |
| 0–15 | 12 | Ready | 166.3 | 7.9 |
| 0–15 | 8 | Ready | 159.5 | 5.6 |
| 0–15 | 16 | Ready | 159.0 | 9.2 |
| 0–11 | 12 | Ordered | 55.5 | 26.5 |
| 0–11 | 12 | Ready | 53.6 | 2.1 |

These are short measurements, not guaranteed training speedups. Identical
checkpoint and seeds were used, but GPU inference action hashes differed in
some runs, so this is not an exact identical-trajectory comparison throughout.
The 0–15 ordered12/ready12/ready8 runs had identical action hashes. Correctness
is separately verified with an identical action stream and exact state comparison.

# Optional compiled observation hotspots

The game engine, RNG, rewards, model schema, sampling decisions and PPO algorithm
are unchanged. `native_hotspots: true` switches CPU actors to Cython-compiled
state/interaction encoders. `encoding_numeric.pyx` owns contiguous buffers and
writes numeric values and categorical attributes in typed loops. It retains
bounds checks, Python math functions, float32 output and explicit missing masks.
Returned observations do not reuse mutable buffers across states.

The ordinary Python path remains the default. Missing or stale native builds
fail explicitly when native mode is requested. The loader verifies hashes of
the source files and binary modules once per process. Rebuild after editing a
compiled source; binary modules are platform/Python-specific and are not tracked.

## Build

Install Cython, Zig and NumPy for the selected interpreter. The tested local
toolchain is Windows x64 / CPython 3.14, Cython 3.3.2 and ziglang 0.17.1.
The compiler tools can live in a project-local directory rather than altering
the Python environment:

```powershell
python -m pip install --target work/native-build-tools Cython==3.3.2 ziglang==0.17.1
python lbal-training/build_native_hotspots.py --tools work/native-build-tools --build-dir work/native-build
```

The Python environment must contain NumPy and Python development headers/import
libraries. No Cython or Zig runtime dependency is required by training workers.
Other platforms/toolchains require rebuilding and running validation first.

## Validate and benchmark

`check_native_hotspots.py --observations <trusted-local-pickle> --config <config>
--output <json>` compares complete encoded observations, list-format encoding,
deterministic trajectories, tensors and model outputs. It also times full
observation encoding in ABBA order. Only load trusted observation pickle files.

`benchmark_native_sampling.py --config <config> --checkpoint <checkpoint>
--native 0 --output <json>` benchmarks the Python sampler. Repeat with `--native 1`
in ABBA order, using `PYTHONHASHSEED=0` for all fresh processes. It freezes model
weights, warms up 128 steps, then measures 256 steps and records an action/outcome
trace hash. Run without concurrent GPU training. This measures sampling throughput,
not PPO-learning speed or full-training speed. PPO KL early stopping must not be
confused with an implementation speedup.

Disable native mode with `native_hotspots: false`; existing checkpoints need no
conversion. Change backends only at a saved update boundary.

## Enable and measured scope

After building, set only `"native_hotspots": true` in the chosen run configuration.
This does not change environment counts, worker counts, CPU thread counts, rollout
length, exploration schedule or optimizer settings. Without this option, the
existing Python encoder remains active. CUDA cache reserve retries are controlled
independently by `rollout_cache_reclaim_memory` (default true).

The original paired ABBA measurement on an RTX 4060 Ti used unchanged parallelism
and weights: observation encoding throughput improved 21.3%; complete sampling
throughput improved 4.66% (1319.6 to 1381.1 decisions/s), with identical trajectory
hashes. Full PPO training throughput was not measured by that comparison.
Before publication, the integrated source passed 2048 observation comparisons,
512 deterministic trajectory steps, identical tensors/model outputs, and CUDA
cache reserve/fallback, cached targets and gradient checks. Hardware and workload
can change the speedup; use the benchmark to measure the target device.

## Windows CPython 3.11 validation

The build explicitly defines `MS_WIN64` for Zig's x64 GNU target because older
Windows Python headers only derive that flag in the MSVC branch. This preserves
the correct pointer/size ABI without modifying the installed Python headers.

On RTX 5080 / Python 3.11.5 / NumPy 2.4.6, the build passed 500 frozen observation
comparisons, 512 trajectory steps, exact tensors/model outputs, and CUDA cache
reclamation/fallback/gradient checks. With 64 environments, 12 workers, CPU 0-11,
and identical frozen weights, the ABBA sampling comparison measured 750.9 Python
versus 811.8 native decisions/s (+8.1%). All four trajectory hashes were identical.
This measures sampling only; it is not a full PPO-training speed claim.
Raw results: `benchmarks/native-performance-5080-py311.json`.

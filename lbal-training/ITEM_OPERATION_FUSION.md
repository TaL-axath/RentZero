# Local best with donor item-operation policy

The 2026-12-10 experiment starts from local survival update 5200 and borrows only
the item-operation scoring branch and gates from remote async update 4400.
It does not replace the local symbol draft, item draft, removal/ordinary operation
heads, shared encoder, critics, or survival auxiliary head.

`model.item_operation_policy=true` adds an optional MLP. It is initialized from
the donor's third policy head and used only for `toggle`, `use`, `swap`, and
`respin` actions in the operation policy context. Toggle and board gates are
copied from the donor. All other logits use the local heads. This is a transfer
initialization, not a claim that donor behavior is reproduced: it consumes the
local shared representation. Both source checkpoints remain intact.

Adam moments for unchanged parameters are mapped by parameter name. Replaced
gates and the new branch start with fresh moments. This is necessary because
inserting the board gate changes numeric parameter IDs before the survival head.

Prepare the exact published pair with:

```powershell
python prepare_item_fusion.py --local LOCAL_SURVIVAL_BEST.pt --donor REMOTE_ASYNC_BEST.pt --run NEW_RUN_DIRECTORY
```

The preparation tool intentionally checks source updates 5200 and 4400. It
requires the trusted local curriculum pool pinned by the local checkpoint's
configuration. It checks all 230 stored states, rejects disabled void portals
affected by the reviewed rule change, then writes a separately fingerprinted
pool for the current environment. Never change a pool fingerprint without
reviewing the environment delta and revalidating its states.

The ordinary conditional probabilities were checked on 230 stored states with
maximum absolute difference below 2e-6; critic differences were below 4e-7.
Separate checks cover control scope, native/Python parity, cycle prevention,
ordinary-action isolation and operation-branch gradients. Full-game validation
is still required: unchanged weights do not imply unchanged trajectories once
new actions are available.

The local continuation uses synchronous PPO, 32 environments, 6 workers and
128 rollout steps (4096 samples/update) to reduce host-memory pressure. It keeps
gamma=1, GAE lambda=.99, learning rate=2e-5, survival coefficient=.05, 25% curriculum
reset probability, and the user's update cap of 10000. Item control masks and
separate control entropy come from the donor. Ordinary entropy remains .008.
The machine launcher logs system commit and per-process private memory every
10 seconds and stops cleanly below 1.5 GiB available commit.

Comparisons must distinguish the original fixed development seeds from the
500 fresh paired seeds (generator 20261210500, environment offset 20000000000).
Once used to validate this transfer, the latter are no longer an untouched
holdout for further tuning. No automatic deployment to the game client occurs.

## Initial measured results

On the 500 paired validation seeds, the fusion won 244/500 (48.8%) versus
248/500 (49.6%) for the unchanged local best. There were 228 shared wins,
20 local-only wins and 16 fusion-only wins (exact paired two-sided p=0.618).
This does not demonstrate improvement. On the original 500 development seeds,
the fusion baseline was 252/500 (50.4%), versus the local source's recorded 52%.
Both source checkpoints are retained; continued training uses a separate run.

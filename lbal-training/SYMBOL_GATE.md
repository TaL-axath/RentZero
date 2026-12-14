# Two-stage symbol selection (draft-v1)

The symbol policy factors the executable action probability into a branch
(pick, skip, reroll) and, for picks, a conditional distribution over legal
symbols. Item offers, board and removal decisions keep their existing policies.
The sampler draws from the joint distribution in one call. Evaluation and the
advisor keep joint MAP for symbols. Choosing the branch with greatest total
mass first would favour a group of individually weak candidates on day one.

## Migration

Run `python check_symbol_gate.py SOURCE.pt` followed by
`python migrate_symbol.py SOURCE.pt MIGRATED.pt CONFIG.json` in lbal-training.
Use a canonical checkpoint with a board specialist and distinct output paths.
Resume with `python train.py --config CONFIG.json --resume MIGRATED.pt --run NEW_NAME`.
Check the remaining schedule, evaluation steps and CUDA configuration first.

Gate scores use a separate copy of the old symbol scorer. The initial take
logit is logsumexp of that copy's legal candidate scores. A zero-initialized
three-output residual sees the global state, candidate summary, count,
concentration and branch availability. The original scorer ranks cards.
At migration the two logsumexp terms cancel, preserving joint logits and
greedy decisions. Existing AdamW moments are retained, appended parameters
start with fresh moments. The old count-sensitive preference can survive
migration. No hard cap or picking penalty is imposed.

## Objective and diagnostics

PPO ratios, full-action KL and displayed policy entropy use executable actions.
The entropy bonus cancels only the derivative of pick mass multiplied by
conditional card entropy. It preserves the within-pick entropy gradient and
the branch entropy gradient. This does not force the take probability to 50%.
The two heads share the transformer and embeddings.

Both training and independent evaluation count optional symbol choices by
pre-action inventory size (<20, 20–24, ≥25). Both skip and at least one pick
must be legal. Each reroll is counted once and its resulting offer is a new
decision. The dashboard uses pooled counts, not averages of batch percentages.
The original all-offers report retains its denominator.

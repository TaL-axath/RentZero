# Conservative migration of item-toggle decisions

Training and evaluation can temporarily suppress item toggles with the top-level
configuration option `disable_item_toggles: true`. This filters only `toggle:*`
actions in actors before encoding and forced-action folding. It leaves the game
rules, `use`/`swap`/`respin` actions, encoder IDs, network structure, gate parameters
and checkpoint compatibility unchanged. The portable configuration currently
enables this mask. Set it to `false` to restore toggle decisions.

`model.toggle_gate_prior = 0.001` enables a learned Bernoulli gate over the
existing candidate policy. The gate predicts whether to toggle an item; the
original candidate scores determine the conditional distribution within the
toggle and non-toggle branches. The total initial toggle probability is 0.1%,
independent of how many toggle actions are legal. The gate consumes the global
state representation and is trained by PPO alongside the existing network.

All legal toggles remain available. No-toggle diagnostic masking is not used
in production. States with only one legal branch keep their original logits.
The actor's existing once-per-item-between-decisions canonicalization remains
in place. Other controls (`use`, `swap`, `respin`) retain their existing policy.

`migrate_toggle_gate.py` accepts the current v2 checkpoint and appends the gate
module, preserving every existing parameter and Adam state. Its new optimizer
states are initialized lazily by Adam. It rejects an already gated checkpoint.
The encoder schema is unchanged; the model configuration and checkpoint gain
the new gate parameters. Models without the option retain the legacy behavior.

Before resuming, compare the migrated source with the gate against the same
source with toggles masked on the same episode seeds. Check stochastic rollouts
as well: positive toggle counts verify that controls were not silently removed.
`check_toggle_gate.py --checkpoint PATH` verifies branch probability invariance,
masking, old conditional preferences, learnable toggles, optimizer migration,
and an actual backward/update step.

Training logs `toggle_choices`, `toggle_opportunities`, and `toggle_choice_rate`.
Optional `eval_min_win_rate` saves `latest.pt` and stops at an evaluation boundary
with `stop_reason: evaluation_regression` if the evaluated score is below the
configured floor. This is a regression safeguard, not a statistical guarantee.

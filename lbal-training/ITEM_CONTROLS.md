# Item-operation policy scope

The current policy supports item toggles, active consumption, swaps and respins.
The constraints below were published in cd2daec and remain in the shared rules:

- `lbal-env/pure_item_scope.py`: passive economic items omit redundant enabled-state
  encoding and normally have no disable choice. 61 positive essences are treated
  as always on under the approved simplification. Native no-toggle rules remain.
- `lbal-env/pure_toggle_context.py`: conservatively masks toggles with no possible
  trigger this spin, accounting for known same-spin generation and permanent
  effects. Uncertain generation retains the choice. Taxed items and recovery of
  disabled items remain available unless native rules forbid toggling.
- `training_workers.py`: each item type can toggle once before the next non-toggle
  action. This prevents repeated same-type on/off loops; it is not a blanket
  prohibition on all sequences of operations. Native UI timing is respected.
- `training_model.py` / `item_control_training.py`: separate toggle and board gates
  and entropy terms prevent a large action count from overwhelming ordinary play.
  The current priors initialize new gates only; trained probabilities are learned.

The client adapter uses the same scope and context rules. Its decision recorder
tracks actual operations to maintain the corresponding same-type toggle restriction.
The historical `configs/ppo_f20_item_controls.json` describes the initial control
migration, not the current production resume configuration. Use
`configs/ppo_async_f20.json` and `ASYNC_TRAINING.md` for the published async model.

## Offline conditional selection audit

From `lbal-training`:

```powershell
python audit_component_selection.py --checkpoint ../training-artifacts/f20-async-20261210/best.pt --output runs/conditional-selection --episodes 500
```

This standalone CUDA evaluation reports choices conditional on existing partners,
including comedian/dog and fruit synergies. It does not add work to training
sampling. The output is `selection.json` and progress JSON, not an HTML report.
Repeated offers in a game are correlated; these statistics are observational,
not proof that one archetype causes higher win rates. A native-enabled checkpoint
requires locally built native extensions as described in ASYNC_TRAINING.md.

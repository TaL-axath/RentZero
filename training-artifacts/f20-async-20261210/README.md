# F20 bounded GPU async best checkpoint

Update **4400**, F20 **261/500 = 52.2%** on the fixed development evaluation seeds.
This is the best recorded evaluation in this async run, not a new holdout test or
proof that it beats models evaluated on other seeds. The full evaluation,
symbol-selection report, compressed training history, exact config, and checksum
are included. `best.pt` includes model and optimizer state.

See `../../lbal-training/ASYNC_TRAINING.md` for resume commands and required features.
The reverted representative-KL experiment is excluded. The source publication
also preserves remote optional survival/memory features; those options are off
in this model's configuration.

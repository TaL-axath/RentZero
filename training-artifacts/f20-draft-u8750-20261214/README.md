# F20 draft-v1

The highest win rate among completed 1,000-game greedy evaluations determines
the checkpoint. The 500-game subset does not determine this ranking.
The checkpoint includes AdamW state and the board specialist. The evaluator
re-saves the selected checkpoint with score metadata, so the original snapshot
and published checkpoint have separate SHA-256 values in manifest.json.

From the repository root, resume on CUDA with the following command.

    python lbal-training/train.py --config training-artifacts/f20-draft-u8750-20261214/config.json --resume training-artifacts/f20-draft-u8750-20261214/best.pt --run f20-draft-resume

The portable configuration disables native hotspots. Re-enable them after
building local extensions if desired. Adjust the training limit and evaluation
schedule before resuming an already completed run.

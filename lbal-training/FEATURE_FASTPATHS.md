# Exact feature-generation fast paths

The entity encoder can write numeric features and masks directly to owned,
contiguous float32/bool buffers with `encode(obs, array_output=True)`. Token order,
IDs, references, transforms and padding conventions are unchanged. Buffers grow
without truncation; returned observations do not alias later encodings. The
default dictionary encoding remains available for debugging and reference checks.

Array-only actors enable this path by default. Set `direct_array_encoding: false`
to use the dictionary-to-array route for a comparison. Other encoder clients keep
their existing interface. The encoder schema and network structure are unchanged;
existing weights and optimizer states require no migration.

Economic candidate features reuse recipient components whose dependency types
are unaffected by a symbol addition/removal. Oyster removal tracks both the removed
oyster and replacement pearl. Item choices and positioned board calculations
retain full recomputation. Reuse is confined to one observation: there is no
cross-step cache of item state, growth or landlord contracts. Static payouts are
reused with the original summation order, avoiding additional Symbol hash lookups.

Run `python lbal-training/check_feature_fastpaths.py` to compare both encoders and
incremental/full economic features exactly. Cases cover every symbol/item,
contracts, instance growth, board action references, 30-choice offers, buffer
growth, storage ownership and random trajectories. `check_economics.py` also
checks economic semantics against deterministic simulator settlements.

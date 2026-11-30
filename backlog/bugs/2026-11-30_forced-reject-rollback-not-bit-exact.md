---
id: "2026-11-30_forced-reject-rollback-not-bit-exact"
title: "Rollback in the deferred-acceptance control is not bit-exact, so forced_reject does not reproduce no_move"
status: "Completed"
priority: "High"
created: "2026-11-30"
last_updated: "2026-11-30"
category: "bugs"
related_cips: ["0046", "0049"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- bugs
- optimisation
- dtcvar
- deferred-acceptance
---

# Task: Rollback in the deferred-acceptance control is not bit-exact

## Description

`phase2_merge.py` has a `forced_reject` arm. It runs the full deferred-acceptance step (matched control chunk, moved chunk) and always rolls back. Its trajectory should therefore equal `no_move` exactly. Before the fix it did not. On `spgp1d_clean` seed 7 the final NLLs were −30.21 (`forced_reject`) and −33.83 (`no_move`). The rollback trajectory check in `main()` reported a maximum |ΔNLL| of 43.5 nats for that seed.

The cause was not a logic error in the rollback. The round trip through `set_opt_params` / `opt_params` is not exact. `opt_params` applies transforms, and L-BFGS on these ill-conditioned windows amplifies a roundoff-sized change into nats.

## Evidence before the fix (2026-11-30)

Probe: `/tmp/rollback_probe.py` (not committed), `spgp1d_clean` seed 7, 7 chunks of 20 after a 60-iteration pre-phase.

| Mode | Final NLL |
| --- | --- |
| `no_move` (plain `optimize`) | −33.833 |
| `roundtrip` (snapshot, control chunk, restore; no move) | −30.245 |
| `moved` (roundtrip plus `apply_move` and a moved chunk, then restore) | −30.245 |
| `extra_opt` (throwaway chunk on a snapshot, then restore) | −30.442 |

- `moved` equals `roundtrip` exactly, so the moved run leaves no trace after restore. The divergence comes from the round trip itself.
- `set_opt_params(opt_params())` changed the vector by 8.9e-16 (max abs). Restore error on the objective was about 1e-9.
- Sensitivity (`roundtrip_exact.py`): scaling the pre-move vector by `1 + 1e-15` moved the final NLL from −30.84 to −27.96 (2.9 nats). `1 + 1e-12` moved it to −20.81 (10 nats).
- Per-block attribution (2026-11-30, 53-element optimiser vector on `spgp1d_clean` seed 7 after pre-iterations): the change is 2.8e-16 in the first 36 entries (inducing windows, including width transform) and 8.9e-16 in two entries after them (indices 40 and 42), in the kernel, scale and beta tail. The probe did not isolate which single transform produces the two tail entries. The fix does not depend on that.

The pre-fix null (`phase2_replicates.csv` before regeneration, 8 jittered starts × 3 seeds) was not zero: median |Δ| 0.51 on `spgp1d_clean`, p90 2.84, max 7.28. That is why it could not serve as a control.

## Resolution (2026-11-30): option (a), bit-exact raw rollback

- Added `CGp::getRawOptParams` / `setRawOptParams` and the `CInducing` raw get/set (`CInducingWeightSpace`). They snapshot the internal parameter storage: inducing `W` and widths, kernel parameters, output scales and beta. No transforms are applied.
- Python: `SparseGPRegression.raw_opt_params()` and `set_raw_opt_params()`. `opt_params` docstring now states it is transformed and not bit-exact.
- `phase2_merge.py` `attempt()`, and the transfers in `phase3_grow.py` and `monotone_check.py`, roll back through the raw path. Jittered starts still use `set_opt_params` on purpose.
- Tests: `python/tests/test_raw_opt_params.py` (bit-exact raw round trip; a rollback after a detour reproduces the control path exactly over three chunks; wrong-length input rejected).

Results after the fix:

- Raw round trip: maximum change 0.0.
- `forced_reject` equals `no_move` exactly in every Phase 2 run: maximum |Δ| 0.0 for all four cases over 24 replicates each (table below). The rollback check reads 0.00e+00.
- Transformed round trip: still 8.9e-16 (kept as documented behaviour; no longer used for rollback).
- Consequence: earlier merge numbers on `spgp1d_*` partly reflected this inexactness. Examples: `merge_split` median paired difference on `spgp1d_clean` moved from −3.7 to −4.0 and on `spgp1d_planted_dups` from −25.1 to −25.0; `merge_split` median on planted seed 29 moved from −75.4 to −77.9. Phase 3 values moved by at most 0.6 nats. No Phase 3 gate verdict changed.

| Case | Max \|forced_reject − no_move\| after fix (24 replicates) |
| --- | --- |
| `spgp1d_clean` | 0.0 |
| `spgp1d_planted_dups` | 0.0 |
| `synth_4d_clean` | 0.0 |
| `synth_4d_planted_dups` | 0.0 |

The reference null for merge effects is now the optimiser noise floor from a 1e-9 jitter (`phase2_noise_floor.csv`, regenerated 2026-11-30 and identical), not the `forced_reject` arm.

## Impact

- The matched-control claim in CIP-0046 (`forced_reject` as the control for the move arms) now holds exactly. Before the fix it held only to roundoff.
- The rollback trajectory check (`main()`, phase2 output) now passes exactly and would fail on a real rollback bug.
- Earlier statements that merge effects should be read against the 2.9-nat sensitivity scale are superseded. Read them against the noise floor.

## Acceptance Criteria

- [x] Identify which transform in `opt_params` / `set_opt_params` loses the last bits. Done per block: the inducing block moves 2.8e-16, and two tail entries move 8.9e-16. Attribution to a single transform in the tail is not done, and is not needed for the fix.
- [x] Decide between (a) bit-exact rollback by restoring the raw internal parameter array, and (b) tolerance. Chosen: (a), by Neil Lawrence on 2026-11-30.
- [x] Raw snapshot is the identity to 0 ulp on all blocks (`test_raw_roundtrip_is_bit_exact`). The transformed `set_opt_params(opt_params())` is not the identity (8.9e-16) and is documented as such.
- [x] `roundtrip` in the probe equals `no_move` exactly: the raw rollback reproduces the control path exactly (`test_raw_rollback_reproduces_control_path_exactly`; rollback check 0.00e+00 on all four cases).
- [x] `forced_reject` equals `no_move` in `phase2_merge.csv` and `phase2_replicates.csv` (max |Δ| 0.0).
- [x] `cip/cip0046.md` Phase 2 text states the exact control and the reference noise floor, and gives the merge differences against that floor.
- [x] `phase2_merge.py` rollback check no longer reports a trajectory difference as a failure (it passes at 0.0).

## Implementation Notes

- Changes are in `CGp.h`, `CGp.cpp`, `CInducing.h`, `CInducing.cpp`, `python/src/wrap_gp.h`, `python/src/wrap_gp.cpp`. The raw path covers sparse models only. GP-LVM \(X\) is not covered and throws `NotImplementedError`.
- Changes affect seeded results only where the round trip was used for rollback. Regenerated: `phase2_merge.csv`, `phase2_replicates.csv`, `phase2_random_add.csv`, `phase3_grow.csv`, `phase3_angle.csv`, `phase3_angle_15_45.csv`, `phase3_dim.csv`. Unchanged on rerun: `table1_baseline.csv`, `phase2_noise_floor.csv`. Not affected by code path: `pre_iter_sweep.csv`.
- The full Python suite passes after the change: 202 passed, 2 skipped (199 earlier, plus 3 new tests).
- The RNG leak fixed in commit `9c7812b` is a separate issue and does not cause this.

## Follow-up (not done here)

- [CIP-0049](../../cip/cip0049.md) (SVI deferred acceptance) snapshots a different state (whitened variational parameters, Adam moments, minibatch schedule). Its restoration gate currently reads "equal to the snapshot to roundoff". When CIP-0049 is implemented, its snapshot should be bit-exact by the same argument: snapshot raw storage, do not round trip through a transform. Not changed on `main` in this task.

## Related

- CIP: 0046 (Phase 2 deferred-acceptance control)
- CIP: 0049 (SVI deferred acceptance, same snapshot/restore pattern; see follow-up)
- Commits: `9c7812b` (randn fix), `000f7ba` (regenerated CIP-0046 outputs), and the raw-rollback commit on `cip0046-split-merge` (see Progress Updates)

## Progress Updates

### 2026-11-30

Task created. Probe shows the divergence comes from the snapshot round trip (8.9e-16 vector change) amplified by chaotic sensitivity (1e-15 perturbation gives 2.9 nats on `spgp1d_clean` seed 7). Not a rollback logic error. No code changed yet.

### 2026-11-30 (resolution)

Chose option (a), bit-exact raw rollback. Implemented `raw_opt_params` / `set_raw_opt_params` in C++ and Python, switched the deferred-acceptance rollback and the Phase 3 transfers to the raw path, and added tests. Full Python suite: 202 passed, 2 skipped. `forced_reject` equals `no_move` exactly on all four cases. Regenerated the affected CIP-0046 CSVs and updated `cip/cip0046.md`. Status set to Completed; CIP-0049 follow-up recorded above.

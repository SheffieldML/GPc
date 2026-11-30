---
id: "2026-11-30_forced-reject-rollback-not-bit-exact"
title: "Rollback in the deferred-acceptance control is not bit-exact, so forced_reject does not reproduce no_move"
status: "Proposed"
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

`phase2_merge.py` has a `forced_reject` arm. It runs the full deferred-acceptance step (matched control chunk, moved chunk) and always rolls back. Its trajectory should therefore equal `no_move` up to the restore error. It does not. On `spgp1d_clean` seed 7 the final NLLs are −30.21 (`forced_reject`) and −33.83 (`no_move`). The rollback trajectory check in `main()` reports a maximum |ΔNLL| of 43.5 nats for that seed.

The cause is not a logic error in the rollback. The round trip through `set_opt_params` / `opt_params` is not exact, and the optimisation is sensitive enough that a roundoff-sized change moves the result by nats.

## Evidence (2026-11-30)

Probe: `/tmp/rollback_probe.py` (not committed), `spgp1d_clean` seed 7, 7 chunks of 20 after a 60-iteration pre-phase.

| Mode | Final NLL |
| --- | --- |
| `no_move` (plain `optimize`) | −33.833 |
| `roundtrip` (snapshot, control chunk, restore; no move) | −30.245 |
| `moved` (roundtrip plus `apply_move` and a moved chunk, then restore) | −30.245 |
| `extra_opt` (throwaway chunk on a snapshot, then restore) | −30.442 |

- `moved` equals `roundtrip` exactly, so the moved run leaves no trace after restore. The divergence comes from the round trip itself.
- `set_opt_params(opt_params())` changes the vector by 8.9e-16 (max abs). Restore error on the objective is about 1e-9.
- Sensitivity (`roundtrip_exact.py`): scaling the pre-move vector by `1 + 1e-15` moves the final NLL from −30.84 to −27.96 (2.9 nats). `1 + 1e-12` moves it to −20.81 (10 nats).

The conditioning of K_uu on this case is about 1e5 to 1e6 (`phase2_merge.csv`, `cond` column). L-BFGS over ill-conditioned windows amplifies roundoff.

### Size of the null

`forced_reject` should be indistinguishable from `no_move`. Its per-replicate differences (from `phase2_replicates.csv`, 8 jittered starts × 3 seeds) give the empirical null for a no-effect comparison:

| Case | Median \|Δ\| | p90 \|Δ\| | Max \|Δ\| |
| --- | --- | --- | --- |
| `spgp1d_clean` | 0.51 | 2.84 | 7.28 |
| `spgp1d_planted_dups` | 0.58 | 4.86 | 28.56 |
| `synth_4d_clean` | 0.000 | 0.003 | 0.007 |
| `synth_4d_planted_dups` | 0.000 | 0.004 | 0.007 |

On `spgp1d` a merge effect has to beat a per-replicate null with p90 of about 3 to 5 nats. The synthetic cases have essentially no null, but they never trigger a merge either.

## Impact

- The matched-control claim in CIP-0046 (`forced_reject` as the control for the move arms) holds only to roundoff. The text and the rollback check overstate what it shows.
- The rollback trajectory check (`main()`, phase2 output) compares trajectories that cannot agree exactly, so it cannot fail for a real rollback bug. As written it is not a valid test.
- Merge effects on `spgp1d` (for example `merge_split` median −3.7 nats on `spgp1d_clean`) should be read against this null before they are cited as improvements.

## Acceptance Criteria

- [ ] Find which transform in `opt_params` / `set_opt_params` loses the last bits (candidates: window-width or offset reparameterisation; check the round-trip on each block separately)
- [ ] Decide between (a) bit-exact rollback by restoring the raw internal parameter array, and (b) keeping the round trip and replacing the trajectory check with a tolerance taken from the null above
- [ ] If (a): `set_opt_params(opt_params())` is the identity to 0 ulp on all blocks; `roundtrip` in the probe equals `no_move` to 0 in the final NLL; `forced_reject` equals `no_move` in `phase2_merge.csv`
- [ ] If (b): the rollback check is replaced by a test that asserts restore error on the objective and compares trajectories against the null, and the CIP text states the null
- [ ] `cip/cip0046.md` Phase 2 text states the null and whether merge differences exceed it
- [ ] `phase2_merge.py` rollback check no longer reports a trajectory difference as a failure

## Implementation Notes

- The fix may touch `CGp`/`CInducing` parameter packing (`opt_params`, `set_opt_params`). If so, changes must go through the surgical commit rule and the Python suite must pass.
- Do not change optimiser behaviour in the `no_move` path. Any change that makes the round trip exact changes seeded results only where the round trip was used; check with the CIP-0046 reruns (`table1_baseline.csv`, `phase2_*.csv`, `phase3_*.csv`).
- The RNG leak fixed in commit `9c7812b` is a separate issue and does not cause this. The probe runs in one process with that fix applied, and the divergence appears with a single model and no construction of a second one.

## Related

- CIP: 0046 (Phase 2 deferred-acceptance control)
- CIP: 0049 (SVI deferred acceptance, same snapshot/restore pattern; check whether it inherits the round trip)
- Commits: `9c7812b` (randn fix), `000f7ba` (regenerated CIP-0046 outputs)

## Progress Updates

### 2026-11-30

Task created. Probe shows the divergence comes from the snapshot round trip (8.9e-16 vector change) amplified by chaotic sensitivity (1e-15 perturbation gives 2.9 nats on `spgp1d_clean` seed 7). Not a rollback logic error. No code changed yet.

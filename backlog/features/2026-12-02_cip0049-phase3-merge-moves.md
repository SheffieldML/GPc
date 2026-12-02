---
id: "2026-12-02_cip0049-phase3-merge-moves"
title: "CIP-0049 Phase 3: merge moves on SVGP with paired replicates"
status: "Completed"
priority: "High"
created: "2026-12-02"
last_updated: "2026-12-02"
category: "features"
related_cips: ["0049"]
owner: "Neil Lawrence"
dependencies: ["2026-12-02_cip0049-phase2-deferred-accept"]
tags:
- backlog
- cip0049
- svgp
- merge
- deferred-acceptance
---

# Task: CIP-0049 Phase 3 merge moves

## Description

Run merge-with-respawn and merge-with-split under the κ/overlap trigger on SVGP weight-space layers, with whitened transfer and CRN minibatch deferred acceptance. Use paired replicates (8 jittered starts per seed, same jitter for every arm) on planted-duplicate and stuck cases.

## Acceptance Criteria

- [x] Harness `phase3_merge_moves.py` logs paired scores for `no_move`, `merge_respawn`, `merge_split`
- [x] Per seed, median paired difference (arm − no_move) on −ELBO is no worse than +1 nat, or the CIP records a failure
- [x] Stuck-state rescue reported for at least two seeds, or the CIP states that SVI did not rescue
- [x] Pytest covers merge-with-split geometry / whitened half transfer

## Implementation Notes

- Reuse Phase 2 snapshot/restore and CRN chunk scoring (`B=32`)
- Whitened transfer only (Phase 2 default)
- Cases: `spgp1d_clean` (stuck), `spgp1d_planted_dups`, `synth_4d_planted_dups`
- Seeds 7, 13, 29; 8 jittered replicates each

## Related

- CIP: 0049
- Documentation: CIP-0049 Implementation Plan Phase 3

## Progress Updates

### 2026-12-02

Task created; Phase 2 merged (#192). Starting Phase 3 on `cip0049-phase3-merge-moves`.

### 2026-12-02 (complete)

Paired gate PASS. `merge_split` helps planted `spgp1d`; stuck `spgp1d_clean` not rescued under CRN accept (documented in CIP). Pytest green.

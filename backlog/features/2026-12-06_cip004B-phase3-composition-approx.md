---
id: "2026-12-06_cip004B-phase3-composition-approx"
title: "CIP-004B Phase 3: SDE composition and approximated sde_RBF/RatQuad/StdPeriodic"
status: "Completed"
priority: "Medium"
created: "2026-12-06"
last_updated: "2026-12-06"
category: "features"
related_cips: ["004B"]
owner: "Neil Lawrence"
dependencies: ["2026-12-06_cip004B-phase1-sde-markov"]
tags:
- backlog
- kernels
- sde
- gpy
- cip004B
---

# Task: CIP-004B Phase 3 — Composition and approximated SDE kernels

## Description

Add block-diagonal SDE stacking for `CCmpndKern` and Kronecker product for `CTensorKern`. Implement approximated `sde_RBF`, `sde_RatQuad`, and `sde_StdPeriodic`.

## Acceptance Criteria

- [x] Sums of SDE-capable kernels expose a stacked `CSdeState`
- [x] `sde_RBF` Padé / spectral form matches GPy for default `approx_order` (balance=false; order 6)
- [x] `sde_StdPeriodic` matches GPy matrices; `sde_RatQuad` either matches a documented approximation or refuses loudly with a GPy-parity note

## Implementation Notes

- `CCmpndKern::sdeStateSpace` → `ndlsde::composeAdditive` (block-diag).
- `CTensorKern::sdeStateSpace` → `ndlsde::composeMultiplicative` (Kronecker sum/prod; periodic uses Pinf as Qc).
- `CSdeRatQuadKern::sdeStateSpace` throws `NotImplementedError` (GPy v1.16.0rc2 parity).
- Verified by `./testSdePhase3` (compound vs dense CGp, RBF/periodic dims, RatQuad refusal).

## Related

- CIP: 004B

## Progress Updates

### 2026-12-06

Task created from accepted CIP-004B.

### 2026-12-06

Implemented composition + approximated kernels; `testSdePhase3` green. Status → Completed.

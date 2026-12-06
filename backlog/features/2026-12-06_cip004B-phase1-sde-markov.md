---
id: "2026-12-06_cip004B-phase1-sde-markov"
title: "CIP-004B Phase 1: CSde contract and exact Markov sde_* kernels"
status: "Completed"
priority: "High"
created: "2026-12-06"
last_updated: "2026-12-06"
category: "features"
related_cips: ["004B"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernels
- sde
- gpy
- cip004B
---

# Task: CIP-004B Phase 1 — Exact Markov `sde_*` kernels

## Description

Define `CSdeState` / discretisation helpers and implement GPy-parity SDE fills for the exact Markov family: `sde_Exponential`, `sde_Matern32`, `sde_Matern52`, `sde_Brownian`, `sde_Linear`, `sde_White`, `sde_Bias`.

## Acceptance Criteria

- [x] `CSde.h` / `CSde.cpp` provide `CSdeState`, matrix exponential, and continuous→discrete helpers via LAPACK/BLAS
- [x] Thin `CSde*Kern` subclasses inherit covariance from the matching base kernel and override `hasSdeRepresentation` / `sdeStateSpace`
- [x] Stream types (`sde_exp`, `sde_matern32`, …) round-trip; `testSdeKern` checks `(F,L,Qc,H,Pinf,P0)` and derivatives against GPy `v1.16.0rc2` formulas

## Implementation Notes

- Match GPy `GPy/kern/src/sde_{stationary,matern,static,brownian,linear}.py` matrix formulas exactly.
- `sde_Linear` needs `t0 = min(X)` stored on the kernel (GPy constructor takes `X`).

## Related

- CIP: 004B

## Progress Updates

### 2026-12-06

Task created from accepted CIP-004B; implementation started on `cip004B-state-space-sde-kernels`.

### 2026-12-06 (completed)

Phase 1 landed: `CSdeState` on `CKern`, `ndlsde::matrixExponential` / `discretiseStationary` / `continuousLyapunov`, seven exact Markov wrappers (`sde_exp`, `sde_matern32`, `sde_matern52`, `sde_white`, `sde_bias`, `sde_brownian`, `sde_lin`), stream factory hooks, `KERN_OBJS` makefile wiring. `./testSdeKern` all checks passed.

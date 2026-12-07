---
author: "Neil Lawrence"
created: "2026-11-30"
id: "004B"
last_updated: "2026-12-07"
status: "Closed"
compressed: true
related_requirements: ["0005", "000E", "0008"]
related_cips: ["004A", "0038", "001D"]
tags:
- cip
- state-space
- sde
- kalman
- kernels
- gpy
title: "State-space GP inference (Kalman/RTS) and GPy sde_* kernels"
---

# CIP-004B: State-space GP inference (Kalman/RTS) and GPy `sde_*` kernels

> CIPs describe HOW to achieve requirements (WHAT). This CIP pairs GPy `v1.16.0rc2`'s `sde_*` kernel family with the \(O(N)\) Kalman filter / Rauch–Tung–Striebel (RTS) state-space inference engine required to run them, split out from [CIP-004A](./cip004A.md).

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work (2026-12-06)
- [x] In Progress - Actively being implemented (2026-12-06, branch `cip004B-state-space-sde-kernels`)
- [x] Implemented - Work complete, awaiting verification (2026-12-06)
- [x] Closed - Verified and complete (2026-12-07)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

In GPy `v1.16.0rc2`, the `sde_*` kernels (`sde_RBF`, `sde_Exponential`, `sde_RatQuad`, `sde_Matern32`, `sde_Matern52`, `sde_Linear`, `sde_StdPeriodic`, `sde_White`, `sde_Bias`, `sde_Brownian`) do not define new covariance functions—they augment existing kernels with a continuous-time linear time-invariant (LTI) SDE representation \((F, L, Q_c, H, P_\infty, P_0)\) and parameter derivatives \((dF, dQ_c, dP_\infty, dP_0)\) consumed by GPy's state-space model (`GPy.models.StateSpace`).

This CIP introduces:
1. A clean C++ state-space kernel interface (`CSdeKern` mixin / companion methods) that leaves dense and sparse `CKern` hot paths untouched.
2. State-space composition for `CCmpndKern` (block-diagonal sum) and `CTensorKern` (Kronecker product).
3. A C++ \(O(N)\) Kalman filter + RTS smoother inference engine using LAPACK/BLAS for matrix exponentials / discretisation and marginal log-likelihood + gradients.
4. Python façade wrappers in `gpc.kern` (`sde_*`) and `gpc.models` (`StateSpace` / GPy-aligned entry point).

## Motivation

- **Flexibility Without a Performance Tax**: Dense GP inference is \(O(N^3)\). For 1D temporal data, state-space conversion gives exact (or high-order Padé/spectral) GP inference in \(O(N)\) time.
- **Compose Through Interfaces**: State-space support should plug into `CKern`, `CCmpndKern`, `CTensorKern`, and `COptimisable` without duplicating optimiser or parameter-path plumbing.
- **LAPACK Owns the Linear Algebra**: Matrix exponentials (e.g. scaling-and-squaring Padé via BLAS/LAPACK), Cholesky solves, and Lyapunov equations stay in C++/LAPACK.
- **Assert Invariants and Verify Against Reference**: Every `sde_*` kernel and the Kalman/RTS marginal likelihood + gradients can be verified directly against both dense `CGp` (exact equivalence for Markov kernels like `Matern32`, `Matern52`, `Exponential`, `Brownian`) and GPy `v1.16.0rc2` `StateSpace`.

## Detailed Description

### 1. C++ State-Space Kernel Contract (`CSdeKern`)

Add an optional interface implemented by SDE-capable kernels (without adding state-space storage to ordinary `CKern` instances):

- `bool hasSdeRepresentation() const`
- `sdeStateSpace(...)`: populates \((F, L, Q_c, H, P_\infty, P_0)\) and parameter derivatives \((dF, dQ_c, dP_\infty, dP_0)\)
- Parameter gradient accumulation compatible with `COptimisable`

`CSdeState` lives in `CSde.h` (struct of `CMatrix` blocks + per-parameter derivative tensors). Default `CKern::hasSdeRepresentation()` is false; thin subclasses (`CSdeExpKern`, …) inherit covariance from the matching base kernel and only override the SDE fill + stream `type`.

### 2. `sde_*` Kernel Coverage (GPy `v1.16.0rc2` parity)

- **Exact Markov**: `sde_Exponential`, `sde_Matern32`, `sde_Matern52`, `sde_Brownian`, `sde_Linear`, `sde_White`, `sde_Bias`
- **Approximated (Padé / Bessel / spectral)**: `sde_RBF`, `sde_RatQuad`, `sde_StdPeriodic`
- **Composition**: `CCmpndKern` (block-diagonal state stacking) and `CTensorKern` (Kronecker state-space product)

Note: GPy `v1.16.0rc2` `sde_RatQuad.sde()` raises `AssertionError("Not Implemented")`. Phase 3 either matches that refusal or ships a documented approximation; preference is a working Padé/spectral form with a test note that GPy itself is incomplete.

### 3. \(O(N)\) Kalman Filter and RTS Smoother

- Discretisation over irregular time steps \(\Delta t_k = t_{k+1} - t_k\) via matrix exponential \(\exp(F \Delta t_k)\) and stationary/Lyapunov process noise \(Q_k\).
- Forward Kalman filter computing marginal log-likelihood \(\log p(y \mid \theta)\) and analytic parameter gradients via forward sensitivity equations.
- Backward RTS smoother for posterior mean and variance at training and arbitrary test time points.
- `COptimisable` integration so SCG / L-BFGS / existing GPc optimisers work out of the box.

### 4. Python Façade

- Export `sde_RBF`, `sde_Exponential`, `sde_RatQuad`, `sde_Matern32`, `sde_Matern52`, `sde_Linear`, `sde_StdPeriodic`, `sde_White`, `sde_Bias`, `sde_Brownian` in `gpc.kern`.
- Expose `StateSpace` model in `gpc.models` aligned with GPy's `StateSpace`.

## Implementation Plan

1. **Phase 1 — `CSdeKern` contract & exact Markov kernels**:
   - Define `CSdeState` / `CSde.h` discretisation utilities (matrix exponential / Lyapunov).
   - Implement `sde_Exponential`, `sde_Matern32`, `sde_Matern52`, `sde_Brownian`, `sde_Linear`, `sde_White`, `sde_Bias`.
2. **Phase 2 — Kalman filter + RTS smoother + `COptimisable`**:
   - Implement forward filter, analytic log-likelihood gradients, and backward RTS smoother.
   - Verify exact agreement with dense `CGp` on Markov kernels and `checkGradients`.
3. **Phase 3 — Composition & approximated SDE kernels**:
   - Add `CCmpndKern` and `CTensorKern` state-space composition.
   - Implement `sde_RBF`, `sde_RatQuad`, and `sde_StdPeriodic`.
4. **Phase 4 — Python façade & GPy `1.16rc2` parity tests**:
   - Wrap `sde_*` in `gpc.kern` and `StateSpace` in `gpc.models`.
   - Add parity tests comparing `sde()` matrices, log-likelihood, gradients, and predictions against GPy `v1.16.0rc2`.

## Backward Compatibility

- Purely additive; no changes to existing `CKern`, `CGp`, or `gpc` APIs.

## Testing Strategy

- **Exactness gate**: For Markov kernels (`Exponential`, `Matern32`, `Matern52`, `Brownian`, and sums thereof), `StateSpace` log-likelihood, gradients, and posterior mean/variance must match dense `CGp` to `ndlutil::MATCHTOL`.
- **Gradient checks**: `checkGradients` on all `sde_*` kernels and composed models.
- **GPy `v1.16.0rc2` parity**: Compare `(F, L, Qc, H, Pinf, P0)` and `StateSpace` predictions against GPy.

## Related Requirements

- [REQ-0005](../requirements/req0005_gpy-aligned-kernel-coverage.md) — GPy-aligned kernel coverage
- [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md) — GPy-facing Python façade
- [REQ-0008](../requirements/req0008_gpy-like-parameter-access.md) — GPy-like parameter access

## Implementation Status

- [x] Phase 1: `CSdeKern` contract & exact Markov `sde_*` kernels (`CSde.h`/`CSde.cpp`, `testSdeKern` green 2026-12-06)
- [x] Phase 2: Kalman filter + RTS smoother + `COptimisable` (`CStateSpace`, `testStateSpace` green 2026-12-06 — Exp/Matern32/Matern52 vs dense `CGp` + gradients)
- [x] Phase 3: Composition (`CCmpndKern` block-diag / `CTensorKern` Kronecker) & approximated `sde_RBF` / `sde_StdPeriodic`; `sde_RatQuad` refuses like GPy (`testSdePhase3` green 2026-12-06)
- [x] Phase 4: Python façade (`gpc.kern.sde_*`, `Kern.sde()`, `gpc.models.StateSpace`) with OptimiserEvent/`describe`/`predict`(+noise) and GPy matrix/LL/grad/predict parity (`test_cip004B_phase4_statespace.py` 29 passed 2026-12-06)
- [x] Close verification 2026-12-07: `testSdeKern`, `testStateSpace`, `testSdePhase3` green; Python Phase 4 29 passed; compressed into [docs/python-facade.md](../docs/python-facade.md)

## References

- GPy `v1.16.0rc2`: `GPy/kern/src/sde_*.py`, `GPy/models/state_space_model.py`, `GPy/models/state_space_main.py`
- [CIP-004A](./cip004A.md) — GPy 1.16rc covariance parity (non-SDE kernels)
- Särkkä & Solin (2019), *Applied Stochastic Differential Equations*

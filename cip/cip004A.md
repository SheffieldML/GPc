---
author: "Neil Lawrence"
created: "2026-11-30"
id: "004A"
last_updated: "2026-12-01"
status: "Closed"
compressed: false
related_requirements: ["0005", "000E", "0008", "0006", "001F"]
related_cips: ["000C", "0014", "001D", "0038", "0048", "004B"]
tags:
- cip
- kernels
- gpy
- parity
- python
- facade
title: "GPy 1.16rc covariance parity — complete remaining GPy.kern catalogue"
---

# CIP-004A: GPy 1.16rc covariance parity — complete remaining `GPy.kern` catalogue

> CIPs describe HOW to achieve requirements (WHAT). This CIP extends [REQ-0005](../requirements/req0005_gpy-aligned-kernel-coverage.md), [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md), and [REQ-0008](../requirements/req0008_gpy-like-parameter-access.md) to close the remaining covariance gap between GPc and **GPy `v1.16.0rc2`** (`GPy/kern/__init__.py`).

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work (2026-11-30)
- [x] In Progress - Actively being implemented (Phase 1 on branch `cip004A-gpy-covariance-parity`)
- [x] Implemented - Work complete, awaiting verification (Phases 1–6 implemented and verified against GPy 1.16.0rc2)
- [x] Closed - Verified and complete (2026-12-01)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

GPc currently matches 22 of GPy `v1.16.0rc2`'s public `GPy.kern` classes across both C++ (`CKern.h`) and the Python façade (`gpc.kern`), covering the core stationary, ARD, periodic, polynomial, MLP, Brownian, `+`/`*` composition, ICM/LCM multi-output, and 1st/2nd-order ODE latent-force (`EQ_ODE1` / `EQ_ODE2`) families ([CIP-000C](./cip000C.md), [CIP-0038](./cip0038.md), [CIP-0048](./cip0048.md)).

This CIP defines a phased plan to implement and wrap the remaining GPy `v1.16.0rc2` covariances so that users migrating from GPy have feature-matched covariance parity across C++ (`CKern`), stream serialisation, CIP-0014 parameter paths, and `gpc.kern`.

## Motivation

- **Interoperate With the GP Ecosystem**: Users porting notebooks and models from GPy `1.16rc` should be able to instantiate the same covariance families without falling back to GPy or rewriting models.
- **Compose Through Interfaces**: Every new covariance arrives as a `CKern` subclass (and thin `gpc.kern` descriptor) that composes freely under `CCmpndKern` (`+`) and `CTensorKern` (`*`).
- **Assert Invariants and Verify Against Reference**: Each kernel ships with `DIMENSIONMATCH` / `BOUNDCHECK` guards, `checkGradients` verification, and numerical reference comparisons against GPy `v1.16.0rc2` (except where GPy itself has documented bugs, as in `EQ_ODE1`/`EQ_ODE2` under [CIP-0048](./cip0048.md)).
- **Flexibility Without a Performance Tax**: All covariance evaluation and gradient accumulation stay in C++ / LAPACK; `gpc.kern` remains a thin descriptor layer.

## Detailed Description

### Baseline: Already Matched in GPc (22 classes)

Already implemented in C++ (`CKern.h`) and wrapped in `gpc.kern`:

- **Composition**: `Kern`, `Add`, `Prod`
- **Stationary**: `RBF` (±ARD), `ExpQuad` (±ARD), `Matern32` (±ARD), `Matern52` (±ARD), `Exponential` (`OU`), `RatQuad` (±ARD), `Cosine`, `Sinc`, `ExpQuadCosine`
- **Periodic**: `StdPeriodic`
- **Static**: `Bias`, `White`
- **Non-stationary / neural**: `Linear` (±ARD), `Poly` (±ARD), `MLP` (±ARD), `Brownian`
- **Multi-output**: `Coregionalize` (plus `IndexWhite`, `util.multioutput.ICM` / `LCM`)
- **ODE / latent-force**: `EQ_ODE1` (`Sim`), `EQ_ODE2` (`Lfm`)
- **GPc extras**: `ArcCosine`, `Conv`, `Whitefixed` (C++), `IntegratedBrownian` (C++)

### Remaining GPy `v1.16.0rc2` Kernels by Phase

#### Phase 1 — Wrap Existing C++ and Static / Precomputed Kernels

| GPy class | GPc C++ class | Stream `type` | Notes |
|-----------|---------------|---------------|-------|
| `WienerVelocity` | `CWienerVelocityKern` (subclass of `CIntegratedBrownianKern`) | `wienervelocity` | Same formula and scaling as GPy `WienerVelocity` (verified); GPy name `WienerVelocity`; wrapped in `gpc.kern` |
| `Fixed` | `CFixedKern` | `fixed` | Fixed Gram matrix \(K = \sigma^2 K_{\text{fixed}}\) |
| `Precomputed` | `CPrecomputedKern` | `precomputed` | Precomputed covariance matrix lookup |
| `WhiteHeteroscedastic` | `CWhiteHeteroscedasticKern` | `whitehetero` | Per-datum diagonal variance vector |

#### Phase 2 — Spectral Periodic Kernels

| GPy class | GPc C++ class | Stream `type` | Notes |
|-----------|---------------|---------------|-------|
| `PeriodicExponential` | `CPeriodicExpKern` | `periodicexp` | Truncated Fourier-series periodic exponential (`n_freq`, `lower`, `upper`) |
| `PeriodicMatern32` | `CPeriodicMatern32Kern` | `periodicmatern32` | Truncated Fourier-series periodic Matérn 3/2 |
| `PeriodicMatern52` | `CPeriodicMatern52Kern` | `periodicmatern52` | Truncated Fourier-series periodic Matérn 5/2 |

#### Phase 3 — Linear, Spline, and Basis-Function Kernels

| GPy class | GPc C++ class | Stream `type` | Notes |
|-----------|---------------|---------------|-------|
| `LinearFull` | `CLinearFullKern` | `linfull` | Low-rank + diagonal linear covariance \(X (W W^\top + \operatorname{diag}(\kappa)) X^\top\) |
| `TruncLinear` | `CTruncLinearKern` | `trunclinear` | Truncated linear covariance |
| `TruncLinear_inf` | `CTruncLinearInfKern` | `trunclinearinf` | Infinite-limit truncated linear covariance |
| `Spline` | `CSplineKern` | `spline` | One-dimensional linear spline covariance (GPy `Spline`, Wahba form) |
| `BasisFuncKernel` | `CBasisFuncKern` | (none) | Abstract base for \(\Phi(X) \operatorname{diag}(v) \Phi(X')^\top\); has no stream type of its own, and each concrete subclass below writes its own |
| `LogisticBasisFuncKernel` | `CLogisticBasisFuncKern` | `logisticbasis` | Logistic sigmoidal basis |
| `LinearSlopeBasisFuncKernel` | `CLinearSlopeBasisFuncKern` | `linslopebasis` | Piecewise linear slope basis |
| `ChangePointBasisFuncKernel` | `CChangePointBasisFuncKern` | `changepointbasis` | Change-point basis |
| `DomainKernel` | `CDomainKern` | `domain` | Domain-restricted indicator basis |
| `PolynomialBasisFuncKernel` | `CPolyBasisFuncKern` | `polybasis` | Polynomial basis |

#### Phase 4 — Symmetry, Grid, and Branching / Split Kernels

| GPy class | GPc C++ class | Stream `type` | Notes |
|-----------|---------------|---------------|-------|
| `Symmetric` | `CSymmetricKern` | `symmetric` | Wraps a base `CKern` with reflection symmetry \(k(x, x') + k(x, -x')\) (or configured transform) |
| `GridRBF` | `CGridRbfKern` | `gridrbf` | Kronecker / grid-structured RBF |
| `SplitKern` | `CSplitKern` | `split` | Branching / split-time covariance |
| `DEtime` (`DiffGenomeKern`) | `CDeTimeKern` | `detime` | Differential expression / branching-time covariance (`DiffGenomeKern` alias in `gpc.kern`) |

#### Phase 5 — Integral, Derivative, and Multi-Output Combinator Kernels

| GPy class | GPc C++ class | Stream `type` | Notes |
|-----------|---------------|---------------|-------|
| `Integral` | `CIntegralKern` | `integral` | 1D integral observation covariance |
| `Integral_Limits` | `CIntegralLimitsKern` | `integrallimits` | 1D integral with explicit lower/upper limits |
| `Multidimensional_Integral_Limits` | `CMultiDimIntegralLimitsKern` | `mdintegrallimits` | Multi-dimensional integral with limits |
| `DiffKern` | `CDiffKern` | `diff` | Derivative observation wrapper over a base `CKern` |
| `IndependentOutputs` | `CIndependentOutputsKern` | `indepoutputs` | Block-diagonal multi-output wrapper |
| `Hierarchical` | `CHierarchicalKern` | `hierarchical` | Hierarchical multi-output covariance |
| `MultioutputKern` | `CMultioutputKern` | `multioutput` | General multi-output kernel combinator |
| `MultioutputDerivativeKern` | `CMultioutputDerivKern` | `multioutputderiv` | Multi-output with derivative observations |

#### Phase 6 — Remaining ODE Kernels

| GPy class | GPc C++ class | Stream `type` | Notes |
|-----------|---------------|---------------|-------|
| `ODE_UY` | `COdeUyKern` | `odeuy` | Coupled input-output 1st-order ODE covariance |
| `ODE_UYC` | `COdeUycKern` | `odeuyc` | Coupled ODE with constant/offset |
| `ODE_st` | `COdeStKern` | `odest` | Spatio-temporal ODE covariance |
| `ODE_t` | `COdeTKern` | `odet` | Temporal ODE covariance |

> **Out of scope (deferred to [CIP-004B](./cip004B.md))**: GPy's `sde_*` state-space kernels (`sde_RBF`, `sde_Exponential`, `sde_RatQuad`, `sde_Matern32`, `sde_Matern52`, `sde_Linear`, `sde_StdPeriodic`, `sde_White`, `sde_Bias`, `sde_Brownian`) do not add new covariance math—they expose continuous-time state-space matrices `(F, L, Qc, H, Pinf, P0)` for \(O(N)\) Kalman/RTS inference and are tracked separately in CIP-004B.

## Implementation Plan

1. **Phase 1**: Verify `CIntegratedBrownianKern` against GPy `WienerVelocity` and wrap it; implement `Fixed`, `Precomputed`, and `WhiteHeteroscedastic` in C++, stream factory, CIP-0014 paths, and `gpc.kern`.
2. **Phase 2**: Implement `PeriodicExponential`, `PeriodicMatern32`, and `PeriodicMatern52` with GPy `1.16rc2` reference fixtures.
3. **Phase 3**: Implement `LinearFull`, `TruncLinear`, `TruncLinear_inf`, `Spline`, and the `BasisFuncKernel` hierarchy.
4. **Phase 4**: Implement `Symmetric`, `GridRBF`, `SplitKern`, and `DEtime` (`DiffGenomeKern`).
5. **Phase 5**: Implement integral (`Integral`, `Integral_Limits`, `Multidimensional_Integral_Limits`), `DiffKern`, and multi-output combinators (`IndependentOutputs`, `Hierarchical`, `MultioutputKern`, `MultioutputDerivativeKern`).
6. **Phase 6**: Implement the remaining ODE kernels (`ODE_UY`, `ODE_UYC`, `ODE_st`, `ODE_t`).

## Backward Compatibility

- Purely additive: no existing `CKern` class, stream type string, or `gpc.kern` constructor changes signature or semantics.
- Existing `.model` files remain readable without migration.

## Testing Strategy

- **C++ unit & gradient tests**: Every new `CKern` is registered in `testKern` (or a dedicated test binary for multi-output/ODE/SDE families), runs `checkGradients`, and checks `DIMENSIONMATCH` / symmetry / positive-semidefiniteness invariants.
- **Reference parity against GPy `v1.16.0rc2`**: A Python parity test suite compares `K(X)`, `K(X, X2)`, `Kdiag(X)`, and parameter gradients (`update_gradients_full` / `dK_dtheta`) between `gpc.kern.*` and `GPy.kern.*` within `ndlutil::MATCHTOL` (documenting any known GPy bugs where GPc follows the exact mathematical definition).
- **Stream round-trip**: Every new kernel passes write → read → `equals` round-trip tests.

## Related Requirements

- [REQ-0005](../requirements/req0005_gpy-aligned-kernel-coverage.md) — GPy-aligned kernel coverage
- [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md) — GPy-facing Python façade
- [REQ-0008](../requirements/req0008_gpy-like-parameter-access.md) — GPy-like parameter access
- [REQ-0006](../requirements/req0006_multioutput-covariance.md) — Multi-output covariance
- [REQ-001F](../requirements/req001F_latent-force-kernels.md) — Latent force kernels

## Implementation Status

- [x] Phase 1: `WienerVelocity` wrap + `Fixed`, `Precomputed`, `WhiteHeteroscedastic` (C++ `testGpyPhase1Kern`, Python `tests/test_cip004a_phase1_gpy_parity.py`; committed in `3eebb55`)
- [x] Phase 2: Spectral periodic kernels (`PeriodicExponential`, `PeriodicMatern32`, `PeriodicMatern52`)
  - [x] Phase 2a: `PeriodicExponential` value path (C++ `CPeriodicExpKern` K/Kdiag/streams/guards, `testGpyPhase2Kern`; Python `PeriodicExponential` K and Kdiag match GPy in `tests/test_cip004a_phase2_gpy_parity.py`; gradients throw `NotImplementedError` until 2b)
  - [x] Phase 2b: `PeriodicExponential` analytic parameter gradients (variance, lengthscale, period; port of GPy `update_gradients_full`; FD-checked in `testGpyPhase2Kern`, matched to GPy in `tests/test_cip004a_phase2_gpy_parity.py`; input gradients `getGradX`/`getDiagGradX` added beyond GPy, FD-checked, since GPy has none)
  - [x] Phase 2c: `PeriodicMatern32` (C++ `CPeriodicMatern32Kern` and the shared `CPeriodicSpectralKern` base, which `PeriodicExponential` now also uses; value, parameter and input gradients FD-checked in `testGpyPhase2Kern`; Python K, Kdiag and gradients match GPy in `tests/test_cip004A_phase2_gpy_parity.py`. GPy 1.16rc2 returns NaN for the period gradient at (variance 0.5, lengthscale 2.5, period 1.2, n_freq 4, lower -1, upper 3), so that entry is checked against finite differences of gpc's own K)
  - [x] Phase 2d: `PeriodicMatern52` (C++ `CPeriodicMatern52Kern`, `periodicmatern52`; the shared spectral base now takes a boundary weight matrix `B_mn` over derivative bases `m, n = 0..M-1` instead of a diagonal `b_m`, which Matern-5/2 needs for its cross terms `B_02 = B_20 = 3 l^2/40`; value, parameter and input gradients FD-checked in `testGpyPhase2Kern`; Python K, Kdiag and gradients match GPy in `tests/test_cip004A_phase2_gpy_parity.py`, with GPy's NaN period gradient at (variance 0.5, lengthscale 2.5, period 1.2, n_freq 4, lower -1, upper 3) checked against finite differences of gpc's own K, as for Matern-3/2)
- [x] Phase 3: `LinearFull`, `TruncLinear*`, `Spline`, and `BasisFuncKernel` family
  - [x] Phase 3a: `LinearFull` (C++ `CLinearFullKern`, `linfull`, with active dimensions; `testGpyPhase3Kern` FD-checks parameter and input gradients and compares values against the formula; Python `gpc.kern.LinearFull` matches GPy `K`, `Kdiag` and the W and kappa gradients in `tests/test_cip004a_phase3_gpy_parity.py`. Parameter names are `W`, `W_1`, … and `kappa`, `kappa_1`, …, a known limitation of CIP-0014 paths for vector parameters)
  - [x] Phase 3b: `Spline` (C++ `CSplineKern`, `spline`, one-dimensional, with `variance` = GPy's v and unconstrained `c`; `testGpyPhase3Kern` checks values, FD parameter and input gradients, active dims, stream and copy; Python `gpc.kern.Spline` matches GPy `K`, `Kdiag` and the `variance` and `c` gradients in `tests/test_cip004a_phase3_gpy_parity.py`. `getVariance` returns v^2, the amplitude on K)
  - [x] Phase 3c: `TruncLinear`, `TruncLinear_inf` (C++ `CTruncLinearKern`, `trunclinear`, and `CTruncLinearInfKern`, `trunclinearinf`, both with ARD and active dimensions; `testGpyPhase3Kern` checks values against the formulas, FD parameter and input gradients, stream, clone and guards. Python `gpc.kern.TruncLinear` and `gpc.kern.TruncLinear_inf` match GPy `K`, `Kdiag` and the variance and delta gradients (`TruncLinear_inf` variances only) in `tests/test_cip004a_phase3_gpy_parity.py`. GPy's `TruncLinear_inf.gradients_X` raises `AttributeError` (no `delta`), so gpc's analytic input gradients are checked against finite differences instead)
  - [x] Phase 3d: `BasisFuncKernel` family (C++ abstract `CBasisFuncKern` plus `CPolyBasisFuncKern` (`polybasis`), `CLinearSlopeBasisFuncKern` (`linslopebasis`), `CDomainKern` (`domain`), `CChangePointBasisFuncKern` (`changepointbasis`), `CLogisticBasisFuncKern` (`logisticbasis`). Variances are shared or per basis function (ARD); logistic slopes are shape parameters, shared or per centre (ARD_slope). `testGpyPhase3Kern` FD-checks parameter and input gradients for every family, and the Python tests match GPy `K`, `Kdiag` and the variance gradients for each. GPy's logistic kernel has no slope gradient and fails on the cross-covariance gradient, so its slopes are checked against finite differences of a NumPy reference. Input gradients are an addition over GPy, which has none)
- [x] Phase 4: `Symmetric`, `GridRBF`, `SplitKern`, `DEtime` / `DiffGenomeKern`
  - [x] Phase 4a: `Symmetric` (C++ `CSymmetricKern`, `symmetric`, wrapping an owned base `CKern` with square transform matrix `A` and even/odd sign; analytic parameter and input gradients FD-checked in `testGpyPhase4Kern`; Python `gpc.kern.Symmetric` matches GPy `K`, `Kdiag` and `update_gradients_full` in `tests/test_cip004a_phase4_gpy_parity.py`)
  - [x] Phase 4b: `GridRBF` (C++ `CGridRbfKern`, `gridrbf`, with `originalDimensions` and ARD; exact `1/originalDimensions` variance gradient FD-checked in `testGpyPhase4Kern`; Python `gpc.kern.GridRBF` matches GPy `K` and lengthscale gradients)
  - [x] Phase 4c: `SplitKern` (C++ `CSplitKern`, `split`, wrapping a base `CKern` with split point `Xp` and branch column `index_dim`; FD-checked in `testGpyPhase4Kern`; Python `gpc.kern.SplitKern` matches GPy `K`, `Kdiag` and `update_gradients_full`)
  - [x] Phase 4d: `DEtime` / `DiffGenomeKern` (C++ `CDeTimeKern`, `detime`, wrapping `CSplitKern` with `idx_p`; FD-checked in `testGpyPhase4Kern`; Python `gpc.kern.DEtime` and `DiffGenomeKern` alias match GPy `K`, `Kdiag` and FD gradients of GPy's `K`)
- [x] Phase 5: Integral, `DiffKern`, and multi-output combinator kernels
  - [x] Phase 5a: `Integral`, `Integral_Limits`, `Multidimensional_Integral_Limits` (C++ `CIntegralKern`, `CIntegralLimitsKern`, `CMultiDimIntegralLimitsKern`; FD-checked + stream round-tripped in `testGpyPhase5Kern`; Python descriptors match GPy `K(X)`, `K(X, X2)`, and `update_gradients_full` in `tests/test_cip004a_phase5_gpy_parity.py`)
  - [x] Phase 5b: `DiffKern` (C++ `CDiffKern`, `diff`, exposing 1st/2nd derivative blocks and parameter-gradient propagation; FD-checked + stream round-tripped in `testGpyPhase5Kern`; Python `gpc.kern.DiffKern` matches GPy `K(X)`, `K(X, X2)`, and `update_gradients_full`)
  - [x] Phase 5c: `IndependentOutputs`, `Hierarchical`, `MultioutputKern`, `MultioutputDerivativeKern` (C++ `CIndependentOutputsKern`, `CHierarchicalKern`, `CMultioutputKern`, `CMultioutputDerivKern`; FD-checked + stream round-tripped in `testGpyPhase5Kern`; Python descriptors match GPy `K(X)`, `K(X, X2)`, and `update_gradients_full`)
- [x] Phase 6: Remaining ODE kernels (`ODE_UY`, `ODE_UYC`, `ODE_st`, `ODE_t`) (C++ `COdeUyKern`, `COdeUycKern`, `COdeStKern`, `COdeTKern` with FD + stream tests in `testGpyPhase6Kern`; Python descriptors match GPy `K`, `K(X, X2)`, `Kdiag`, and `update_gradients_full` in `tests/test_cip004a_phase6_gpy_parity.py`)

## References

- GPy `v1.16.0rc2`: `GPy/kern/__init__.py`
- [CIP-000C](./cip000C.md) — Initial GPy-aligned kernel catalogue
- [CIP-0038](./cip0038.md) — GPy `kern` inventory on `gpc`
- [CIP-0048](./cip0048.md) — SIM and LFM latent force kernels
- [CIP-004B](./cip004B.md) — State-space GP inference and `sde_*` kernels

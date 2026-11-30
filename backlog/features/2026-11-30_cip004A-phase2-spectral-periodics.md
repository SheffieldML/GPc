---
id: "2026-11-30_cip004A-phase2-spectral-periodics"
title: "CIP-004A Phase 2: Implement PeriodicExponential, PeriodicMatern32, PeriodicMatern52"
status: "In Progress"
priority: "Medium"
created: "2026-11-30"
last_updated: "2026-11-30"
category: "features"
related_cips: ["004A"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernels
- gpy
- cip004A
---

# Task: CIP-004A Phase 2 — Spectral Periodic Kernels

## Description

Implement Phase 2 of CIP-004A: GPy's truncated Fourier-series spectral periodic kernels (`PeriodicExponential`, `PeriodicMatern32`, `PeriodicMatern52`) in C++, stream serialisation, CIP-0014 paths, and `gpc.kern`.

## Acceptance Criteria

- [x] `CPeriodicExpKern` (`periodicexp`), `CPeriodicMatern32Kern` (`periodicmatern32`), and `CPeriodicMatern52Kern` (`periodicmatern52`) implemented in C++ with `n_freq`, `lower`, `upper`, `variance`, `lengthscale`, `period`
- [x] `testKern` / `checkGradients` and stream round-trip tests pass for all three
- [x] `gpc.kern.PeriodicExponential`, `PeriodicMatern32`, `PeriodicMatern52` match GPy `v1.16.0rc2` (`K`, `Kdiag`, gradients) within `ndlutil::MATCHTOL`

## Implementation Notes

- Reference implementation in GPy `GPy/kern/src/periodic.py`.

## Related

- CIP: 004A

## Progress Updates

### 2026-11-30

Task created from accepted CIP-004A.

### 2026-11-30 (investigation, local only)

Verified against GPy `v1.16.0rc2` (`GPy/kern/src/periodic.py`):

- `K(X, X2) = F(X) G^{-1} F(X2)^T` exactly (max difference 0.0 for all three families, `n_freq=4`, `lower=0`, `upper=4`, `period=2`).
- Basis: `2*n_freq` functions, `alpha = 1`, `omega_k = 2*pi*ceil(j/2)/period` (each frequency repeated for the cos/sin pair), phases alternate `-pi/2, 0`.
- `G` comes from `Gram_matrix()`: an RKHS Gram of the spectral subspace over `[lower, upper]`, built via `_cos_factorization` and `_int_computation`. `_int_computation` falls back to `Gint2` where `Gint1` is NaN (removable singularity at `omega1 = omega2`).
- Gradients (`update_gradients_full`, ~300 lines per family) are the expensive part.

Decision: exact analytic gradients (user choice), not finite differences on `G`.

Scope note: the `PeriodicExponential` gradient path alone is ~110 lines of GPy (`IPPprim`/`IPPint` families with NaN and inf fallbacks at coincident frequencies, plus `dGint_dper`); Matern-3/2 and Matern-5/2 are larger. Suggested order: (2a) `PeriodicExponential` value path in C++ with Python K parity; (2b) its gradients, FD-checked and compared to GPy `update_gradients_full`; (2c) Matern-3/2; (2d) Matern-5/2. Nothing in C++ yet.

### 2026-11-30 (Phase 2a implemented, local only)

- `CPeriodicExpKern` in `CKern.cpp`/`CKern.h`: caches `G^{-1}` and the basis frequencies/phases, rebuilt by `_updateGram()` on every parameter change. Registered as `periodicexp` (`PeriodicExponential` in `gpyComponentName`); `readKernFromStream` and `typesCompatible` updated.
- Copy constructor restores parameters after `setInputDim` (which resets them to initial values); a regression in an earlier draft would have silently reset copies.
- Gradients (`getGradParam`, `getGradX`, `getDiagGradX`) throw `NotImplementedError` until 2b.
- Python: `wrap_gp.cpp` (`periodicexp` constructor with `n_freq`, `lower`, `upper`; `applyAtomicParams`) and `gpc.kern.PeriodicExponential`.
- Verification: `testGpyPhase2Kern` passes (periodicity, symmetry, PSD, Kdiag, variance scaling, stream and copy round-trip, guards). `tests/test_cip004a_phase2_gpy_parity.py` passes against GPy `v1.16.0rc2` for four parameter sets (K, K(X,X2), Kdiag; rtol 1e-7). Full Python suite: 221 passed, 1 skipped. `testKern`, `testParamPaths`, `testSimKern`, `testGpyPhase1Kern` pass.
- Not yet done: gradient parity (2b); PeriodicMatern32 (2c); PeriodicMatern52 (2d).

### 2026-11-30 (Phase 2b implemented, local only)

- `getGradParam` for `variance`, `lengthscale` and `period` is a port of GPy 1.16rc2 `PeriodicExponential.update_gradients_full`: cosine factorisation, the `_int_computation` integrals with the equal-frequency fallback, and the `IPPprim`/`IPPint` integration-by-parts terms with GPy's NaN/inf fallbacks.
- Verification: finite differences of `K` agree for self and cross covariances over four parameter sets, with a guard against a vacuous pass (`testGpyPhase2Kern`). The gradient of `sum(cov * K)` matches GPy's `update_gradients_full` to `rtol=1e-6` (`tests/test_cip004a_phase2_gpy_parity.py`, new `Kern._grad_params` via `kern_grad_params`).
- Input gradients: `getGradX` and `getDiagGradX` are implemented (`dF/dx = -omega sin(omega x + phi)`, product rule for the diagonal, zero in inactive columns). GPy 1.16rc2 has no input gradient for periodic kernels, so this is an addition beyond parity. Checked against finite differences, including a two-column input with `active_dims` selecting column 1, and `addG` accumulation.
- Full Python suite: 225 passed, 1 skipped. `testKern`, `testParamPaths`, `testSimKern`, `testGpyPhase1Kern`, `testGpyPhase2Kern` pass.
- Not yet done: PeriodicMatern32 (2c); PeriodicMatern52 (2d).

### 2026-11-30 (Phase 2c implemented, local only)

- Refactor first: the exponential-specific code moved into `CPeriodicSpectralKern`, which holds the Gram matrix, basis, streams, and parameter and input gradients. Subclasses supply the family through protected hooks: the number of factor columns `J`, the coefficients `coef_j(l)` and their lengthscale derivatives, the Gram scale `gc(l)`, and the lower-boundary weights `b_m(l)` for basis derivatives `m = 0..M-1`. `CPeriodicExpKern` (`J=2`, `M=1`) and `CPeriodicMatern32Kern` (`J=3`, `M=2`, `b_1 = l^2/3`, `gc = l^3/(12 sqrt 3)`) are the two concrete classes. `cosFactor` is now N-column.
- Refactor check: `testGpyPhase1Kern`, `testGpyPhase2Kern` (exponential FD checks and copy/stream round-trip), `testKern`, `testParamPaths` and `testSimKern` pass; the Python parity tests for `PeriodicExponential` are unchanged and pass.
- `CPeriodicMatern32Kern` registered as `periodicmatern32` (`PeriodicMatern32` in `gpyComponentName`, `typesCompatible`, `readKernFromStream`); `wrap_gp.cpp` builds it from `gpc.kern.PeriodicMatern32`.
- C++ tests: `testGpyPhase2Kern` gained Matern-3/2 value tests (periodicity, symmetry, PSD, Kdiag, variance scaling), stream and copy round-trip, guards, and FD checks for parameter gradients and input gradients over four parameter sets.
- Python: `gpc.kern.PeriodicMatern32` and `tests/test_cip004a_phase2_gpy_parity.py` (K, K(X,X2), Kdiag against GPy at rtol 1e-7; gradients checked against finite differences of gpc's K and against GPy wherever GPy is finite).
- Finding: GPy 1.16rc2's `PeriodicMatern32.update_gradients_full` returns NaN for the period gradient at (variance 0.5, lengthscale 2.5, period 1.2, n_freq 4, lower -1, upper 3), for both self and cross covariance. gpc's value is finite and agrees with central differences of gpc's K (self: 0.0524365 by FD vs 0.052437 analytic). The exponential kernel matches GPy at the same inputs, so the NaN is specific to GPy's Matern-3/2 period path. Recorded here; it does not block 2c.
- Full Python suite: 236 passed, 1 skipped.
- Not yet done: PeriodicMatern52 (2d). GPy's Matern-5/2 `Gram_matrix` (periodic.py ~535-565) uses four factor columns and boundary terms with cross pairs, `b0 F0 F0^T + b1 F2 F2^T + b2 F1 F1^T + b3 F2 F0^T + b4 F0 F2^T`, so the boundary hook must become a weight matrix `B_mn` (diagonal for Matern-3/2, with off-diagonal `B_02 = B_20` for Matern-5/2) rather than the current diagonal `b_m`.

### 2026-11-30 (Phase 2d implemented, local only)

- Generalised the boundary term in `CPeriodicSpectralKern` from a diagonal `b_m` to a weight matrix `B_mn` over derivative bases `m, n = 0..M-1`. The Gram matrix is now `G = (gc(l) Gint + sum_{m,n} B_mn(l) F^(m) F^(n)^T) / variance`, and the length-scale and period derivatives use the same double sum. Exponential and Matern-3/2 have diagonal `B` (unchanged values); Matern-5/2 has `B_00 = 9/8`, `B_11 = 3 l^2/5`, `B_22 = 9 l^4/200`, `B_02 = B_20 = 3 l^2/40`.
- `CPeriodicMatern52Kern` (`J = 4`, `M = 3`, `gc = 3 l^5 / (400 sqrt 5)`) registered as `periodicmatern52` (`PeriodicMatern52` in `gpyComponentName`, `typesCompatible`, `readKernFromStream`); `wrap_gp.cpp` builds it from `gpc.kern.PeriodicMatern52`.
- C++ tests: `testGpyPhase2Kern` gained Matern-5/2 value tests, stream and copy round-trip, guards, and FD checks for parameter and input gradients over four parameter sets.
- Test change: the FD "gradients are non-trivial" guard was an absolute `1e-3`. At (variance 0.5, lengthscale 2.5, period 1.2, n_freq 4) the Matern-5/2 kernel is very smooth and `max|K| = 3.5e-5`, so the guard now scales with `max|K|` (`1e-3 * max|K|`). The per-parameter FD comparisons were unchanged and passed; the guard still rejects an all-zero gradient.
- Python: `gpc.kern.PeriodicMatern52` and 11 new tests in `tests/test_cip004a_phase2_gpy_parity.py`. K, K(X,X2) and Kdiag match GPy at rtol 1e-7. Gradients match GPy's `update_gradients_full` wherever GPy is finite. GPy 1.16rc2 again returns NaN for the period gradient at (0.5, 2.5, 1.2, 4, -1, 3), self and cross; gpc's value there is checked against finite differences of gpc's own K.
- Full Python suite: 247 passed, 1 skipped. C++ `testGpyPhase2Kern`, `testGpyPhase1Kern`, `testKern`, `testParamPaths`, `testSimKern` pass.
- Phase 2 is complete (2a–2d). Acceptance criteria above are ticked on this basis. The third criterion ("match GPy within `MATCHTOL`") holds for all values and for every gradient GPy returns finite, with the GPy NaN period gradient at the one parameter set noted above as the exception.

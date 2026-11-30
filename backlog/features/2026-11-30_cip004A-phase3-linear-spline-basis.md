---
id: "2026-11-30_cip004A-phase3-linear-spline-basis"
title: "CIP-004A Phase 3: Implement LinearFull, TruncLinear*, Spline, and BasisFuncKernel family"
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

# Task: CIP-004A Phase 3 — Linear, Spline, and Basis-Function Kernels

## Description

Implement Phase 3 of CIP-004A:
- `LinearFull`, `TruncLinear`, `TruncLinear_inf`, `Spline`
- `BasisFuncKernel` and its subclasses: `LogisticBasisFuncKernel`, `LinearSlopeBasisFuncKernel`, `ChangePointBasisFuncKernel`, `DomainKernel`, `PolynomialBasisFuncKernel`

## Acceptance Criteria

- [ ] All 10 kernels implemented as `CKern` subclasses with `DIMENSIONMATCH` / `BOUNDCHECK`, `checkGradients`, and stream round-trip tests
- [ ] Exposed in `gpc.kern` with GPy `v1.16.0rc2` constructor signatures and CIP-0014 parameter paths
- [ ] Parity tests match GPy `v1.16.0rc2` (`K`, `Kdiag`, gradients) within `ndlutil::MATCHTOL`

## Implementation Notes

- Reference implementations in GPy `linear.py`, `trunclinear.py`, `spline.py`, and `basis_funcs.py`.
- `CBasisFuncKern` can share the \(\Phi(X) \operatorname{diag}(v) \Phi(X')^\top\) BLAS GEMM path across all basis-function subclasses.

## Related

- CIP: 004A

## Progress Updates

### 2026-11-30

Task created from accepted CIP-004A.

### 2026-11-30 (Phase 3a: LinearFull, local branch `cip004A-phase3-linear-basis`)

- `CLinearFullKern` (`linfull`; `LinearFull` in `gpyComponentName`, `typesCompatible`, `readKernFromStream`) implements \(K = X (W W^\top + \operatorname{diag}\kappa) X'^\top\). Parameters are W (row-major, `input_dim x rank`) then kappa (positive transform). `setVariance` throws because the kernel has no single variance; `getVariance` returns \(\operatorname{tr} P\).
- Active dimensions: the kernel gathers the `activeDims` columns (as the other kernels do) and scatters input gradients back to the full width.
- Parameter names are `W`, `W_1`, … and `kappa`, `kappa_1`, … from `canonicalLeafName`. This is a known limitation of CIP-0014 paths for vector parameters; a per-entry naming scheme is left for a later change.
- C++ `testGpyPhase3Kern`: values against an independent evaluation, FD parameter gradients (cross and self) at rank 1 and 2, FD input gradients, active dimensions, stream and copy round-trip, guards. Passes.
- Python: `gpc.kern.LinearFull(input_dim, rank=1, *, W=None, kappa=None, active_dims=None)`. `tests/test_cip004a_phase3_gpy_parity.py` matches GPy `v1.16.0rc2` `K`, `K(X, X2)`, `Kdiag` (rtol 1e-12) and the W and kappa gradients of `update_gradients_full` (rtol 1e-10) for three (d, rank) pairs; finite-difference and active-dims tests included. Full Python suite: 260 passed, 1 skipped.
- Not yet done: Spline (3b), TruncLinear and TruncLinear_inf (3c), the BasisFuncKernel family (3d).

### 2026-11-30 (Phase 3b: Spline, branch `cip004A-phase3b-spline`)

- `CSplineKern` (`spline`; `Spline` in `gpyComponentName`, `typesCompatible`, `readKernFromStream`) implements GPy's one-dimensional \(K = v^2 [1 + (1+c) u u'/16 + (c/3)(|x-x'|^3 - (u^3 + u'^3))/4096]\) with \(u = x + 8\). Parameters are `variance` (\(v\), positive transform, GPy's variance) then `c` (unconstrained). `getVariance` returns \(v^2\), the amplitude on K as `CGplvm` uses it. `setVariance(s)` sets \(v = \sqrt{s}\).
- `inputDim` must be 1 (GPy's formula is one-dimensional). `getGradX` and `getDiagGradX` are provided (GPy raises NotImplementedError there).
- C++ `testGpyPhase3Kern`: hand value at (0,0), the \(c = 0\) closed form, independent scalar evaluation, FD parameter gradients (cross and self) including negative \(c\) on a wide input range, FD input gradients, active dimensions, stream and copy round-trip, guards. Passes.
- Python: `gpc.kern.Spline(input_dim=1, variance=1.0, c=1.0, *, active_dims=None)`. The parity tests match GPy `v1.16.0rc2` `K`, `K(X, X2)`, `Kdiag`, and the `variance` and `c` gradients of `update_gradients_full` against GPy at rtol 1e-10 and 1e-12. Finite-difference and active-dims tests are included. Full Python suite: 301 passed, 1 skipped.
- Not yet done: TruncLinear and TruncLinear_inf (3c), the BasisFuncKernel family (3d).

### 2026-11-30 (Phase 3c: TruncLinear and TruncLinear_inf, branch `cip004A-phase3b-spline`)

- `CTruncLinearKern` (`trunclinear`) implements \(K = \sum_q v_q \max(0, (x_q - \delta_q)(x'_q - \delta_q))\), with parameters `variances` then `delta`, shared (ARD off) or per dimension (ARD on). `CTruncLinearInfKern` (`trunclinearinf`) implements the GPy \(g(a, b)\) with a fixed interval \([l, u]\) and variances only. GPy's `TruncLinear_inf.gradients_X` raises `AttributeError` (no `delta`), so the analytic input gradients here are checked by finite differences.
- C++ `testGpyPhase3Kern`: reference values, FD parameter and input gradients (cross and self), ARD and active dimensions, stream, clone, guards. Passes.
- Python: `gpc.kern.TruncLinear(input_dim=1, variances=1.0, delta=0.0, *, ARD=False, active_dims=None)` and `gpc.kern.TruncLinear_inf(input_dim, interval, variances=1.0, *, ARD=False, active_dims=None)`. Parity tests match GPy `K`, `K(X, X2)`, `Kdiag` (rtol 1e-12) and the gradients of `update_gradients_full` (rtol 1e-10), for both ARD settings.

### 2026-11-30 (Phase 3d: BasisFuncKernel family, branch `cip004A-phase3b-spline`)

- Abstract `CBasisFuncKern` (no stream type) with the concrete kernels `CPolyBasisFuncKern` (`polybasis`), `CLinearSlopeBasisFuncKern` (`linslopebasis`), `CDomainKern` (`domain`), `CChangePointBasisFuncKern` (`changepointbasis`) and `CLogisticBasisFuncKern` (`logisticbasis`). Each implements GPy's basis from `basis_funcs.py`; the variances come first, then the logistic slopes (shared or per centre).
- GPy's `LogisticBasisFuncKernel` has no slope gradient, and its cross-covariance gradient fails in an einsum. The Python tests therefore check its slopes against finite differences of a NumPy reference, and its self-covariance variance gradient against GPy.
- C++ `testGpyPhase3Kern`: FD parameter and input gradients for every family, values against independent references, active dimensions, stream and clone, guards. Passes.
- Python: `gpc.kern.PolynomialBasisFuncKernel(input_dim=1, degree=1, variance=1.0, *, ARD=True, active_dims=None)`, `LinearSlopeBasisFuncKernel(input_dim, start, stop, variance=1.0, *, ARD=False, active_dims=None)`, `DomainKernel(input_dim, start, stop, variance=1.0, *, ARD=False, active_dims=None)`, `ChangePointBasisFuncKernel(input_dim, changepoint, variance=1.0, *, ARD=False, active_dims=None)`, `LogisticBasisFuncKernel(input_dim, centers, variance=1.0, slope=1.0, *, ARD=False, ARD_slope=True, active_dims=None)`. Parity tests match GPy `K`, `Kdiag` and variance gradients for each family.
- Phase 3 is complete (3a to 3d). Full Python suite: 321 passed, 1 skipped. C++ `testGpyPhase1Kern`, `testGpyPhase2Kern` and `testGpyPhase3Kern` all pass.
- Status: Phase 3 done; ready to commit on `cip004A-phase3b-spline` and open the pull request once the user approves.

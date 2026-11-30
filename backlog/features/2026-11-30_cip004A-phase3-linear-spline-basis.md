---
id: "2026-11-30_cip004A-phase3-linear-spline-basis"
title: "CIP-004A Phase 3: Implement LinearFull, TruncLinear*, Spline, and BasisFuncKernel family"
status: "Ready"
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

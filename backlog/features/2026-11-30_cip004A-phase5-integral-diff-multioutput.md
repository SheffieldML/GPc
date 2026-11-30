---
id: "2026-11-30_cip004A-phase5-integral-diff-multioutput"
title: "CIP-004A Phase 5: Implement Integral*, DiffKern, IndependentOutputs, Hierarchical, Multioutput*"
status: "Completed"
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

# Task: CIP-004A Phase 5 — Integral, Derivative, and Multi-Output Combinator Kernels

## Description

Implement Phase 5 of CIP-004A:
- Integral kernels: `Integral`, `Integral_Limits`, `Multidimensional_Integral_Limits`
- Derivative wrapper: `DiffKern`
- Multi-output combinators: `IndependentOutputs`, `Hierarchical`, `MultioutputKern`, `MultioutputDerivativeKern`

## Acceptance Criteria

- [x] All 8 kernels implemented in C++ with `DIMENSIONMATCH` / `BOUNDCHECK`, `checkGradients`, and stream round-trip tests
- [x] Exposed in `gpc.kern` with GPy `v1.16.0rc2` constructor signatures
- [x] Parity tests match GPy `v1.16.0rc2` (`K`, `Kdiag`, gradients) within `ndlutil::MATCHTOL`

## Implementation Notes

- Reference implementations in GPy `integral.py`, `integral_limits.py`, `multidimensional_integral_limits.py`, `diff_kern.py`, `independent_outputs.py`, `multioutput_kern.py`, `multioutput_derivative_kern.py`.

## Related

- CIP: 004A

## Progress Updates

### 2026-11-30

Task created from accepted CIP-004A.

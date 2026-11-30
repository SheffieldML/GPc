---
id: "2026-11-28_cip0043-phase0-relu-kernel"
title: "CIP-0043 Phase 0: CReluKern and CReluardKern, factory, testKern"
status: "Completed"
priority: "High"
created: "2026-11-28"
last_updated: "2026-11-28"
category: "features"
related_cips: ["0043"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernel
- relu
- mlp
---

# Task: CIP-0043 Phase 0 — ReLU kernel, factory, gradients

## Description

Add `CReluKern` and `CReluardKern` with the `CMlpKern` parameter set (`weightVariance`, `biasVariance`, `variance`; per-dimension weight variances for ARD). Register `relu` / `reluard` in the type/name tables and the stream factory. Parameterisation, class layout and the `ArcCosine` relationship follow the decisions in CIP-0043.

## Acceptance Criteria

- [x] `compute` (three overloads), `computeElement`, `diagComputeElement`, `getGradParams` (both overloads), `getGradX`, `getDiagGradX`, `clone`, versioned stream read/write.
- [x] Factory and name tables register `relu`, `reluard`; parameter paths (`relu.weight_variance`, …) resolve.
- [x] `testRelu` (not `testKern`, whose fixtures need matio and MATLAB `.mat` files that do not exist for ReLU) covers both kernels: symmetry, PSD, finite-difference gradients including θ≈0 and θ≈π.
- [x] Monte Carlo wide-ReLU-network oracle agrees with the closed form within the Monte Carlo standard error.
- [x] `relu(1,1,1)` equals `arccos` order 1 up to the documented constant (relu = 0.5 × arccos order 1).
- [x] Stream round-trip and `equals` at `ndlutil::MATCHTOL`.
- [x] `make testRelu` builds and `./testRelu` passes.

## Implementation Notes

Reuse `arccosClampCos` and the `J_0 = π − θ` form of the derivative from `CArcCosineKern::getGradX`. Document the flat direction in `(weightVariance, biasVariance, variance)` in the class comment.

## Related

- CIP: 0043

## Progress Updates

### 2026-11-28

Task created, Ready.

### 2026-11-28

Implemented on branch `cip0043-relu-kernel` (worktree `GPc-cip0043`). `CReluKern` and `CReluardKern` in `CKern.h` / `CKern.cpp`; `testRelu.cpp` added to the makefile (`tests`, `matio-tests`, run list). `./testRelu`: 99 checks, 0 failures. Monte Carlo (4e6 hidden units) agrees with the closed form within 5 standard errors; finite-difference relative errors about 1e-10, including a duplicated point and a near-antipodal pair; `relu(1,1,1) = 0.5 * arccos1` to 2e-16. A deliberate error in `getGradX` is caught by the gate. `getGradParam(index, …)` is implemented (via the full gradient), unlike `CMlpKern`. Not changed: the MATLAB `fromMxArray` factory (no `arccos` there either).

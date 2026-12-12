---
author: "Neil Lawrence"
created: "2026-12-12"
id: "005D"
last_updated: "2026-12-12"
status: "Closed"
compressed: true
related_requirements: ["0024", "0019", "000E"]
related_cips: ["005C", "0033", "0036", "0034"]
tags:
- cip
- ep
- epdtc
- sparse
- classification
- gpy
- python
title: "Sparse EP / EPDTC on CGp and gpc classification"
---

# CIP-005D: Sparse EP / EPDTC on `CGp` and `gpc` classification

> CIPs describe HOW to achieve requirements (WHAT). This CIP implements Wave 1 of [CIP-005C](./cip005C.md) / [REQ-0024](../requirements/req0024_gpy-116-full-equivalence.md): GPy-aligned **EPDTC** sparse expectation propagation for Bernoulli classification on `CGp`, exposed through `gpc`.

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work (2026-12-12)
- [x] In Progress - Actively being implemented
- [x] Implemented - Work complete, awaiting verification
- [x] Closed - Verified and complete (2026-12-12)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

Dense FTC EP landed in [CIP-0033](./cip0033.md) / [CIP-0036](./cip0036.md) and refuses sparse approximations. GPy 1.16 exposes `EPDTC` (EP with DTC inducing structure on `K_mm`, `K_mn`). This CIP ports that algorithm into `CEpInference` / `CGp`, lifts the FTC-only raise, and wires `GPClassification` / `SparseGPClassification` for sparse EP.

## Motivation

- Largest remaining GPy classifier hole for porting.
- Reuses `CapCavityMoments` and site workspace patterns from CIP-0033/0034.
- Verify against GPy 1.16.0 EPDTC on small problems.

## Detailed Description

### C++ — `CEpInference::runDTC`

Mirror GPy `EPDTC.expectation_propagation(Kmm, Kmn, Y, likelihood)`:

- Sites \((\tilde\tau, \tilde\nu)\) on \(N\) data points.
- Posterior diag / cavity updates via DTC recompute (`posteriorParamsDTC`-style Cholesky on inducing side).
- After convergence, sparse Gaussian regression / VarDTC-style bound with site precision and \(\tilde\mu = \tilde\nu/\tilde\tau\) as targets (GPy `EPDTC.inference` → `VarDTC`).

### C++ — `CGp`

- `setEpInference(true)` accepts DTC (and documented FITC if matched) when inducing points exist; refuse PITC / unsupported mixes loudly.
- `epLogLikelihood` / `epLatentMeanVar` / gradients route through `runDTC` when sparse.
- `checkGradients` on a tiny Bernoulli–probit DTC problem.

### Python

- `GPClassification(..., Z=..., approx="dtc"|"epdtc", inference="ep")`.
- `SparseGPClassification` uses EP (probit) rather than Gaussian `SparseGPRegression` when `likelihood` is Bernoulli/probit.
- Lift FTC-only messages in `wrap_gp.cpp`.

### Non-goals

- Sparse Laplace (separate if needed).
- Multi-class block EPDTC.
- Changing dense FTC EP defaults.

## Implementation Plan

1. `CEpInference` DTC EP core + unit tests vs dense EP on small \(N=M\) (inducing = data → match FTC).
2. Wire `CGp` sparse EP path + `testEp` sparse case.
3. Python façade + pytest vs GPy 1.16.0 when available / native \(N=M\) gate.
4. Update capability matrix + docs; Close.

## Backward Compatibility

- Additive. Dense FTC EP unchanged.
- Models that called `setEpInference` on sparse approx begin to succeed for DTC.

## Testing Strategy

- \(N=M\), \(Z=X\): sparse EP log-marginal and predictions match FTC EP within `MATCHTOL`.
- `checkGradients` on DTC EP.
- Optional GPy 1.16.0 parity on a seeded toy.

## Related Requirements

- [REQ-0024](../requirements/req0024_gpy-116-full-equivalence.md), [REQ-0019](../requirements/req0019_nonconjugate-inference-ep-laplace.md), [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md)

## Implementation Status

- [x] `CEpInference::runDTC` + \(N=M\) / FTC gates in `testEp`
- [x] `CGp` sparse EP wiring + `testEp`
- [x] Python façade + pytest (`test_cip005D_epdtc.py`)
- [x] Matrix / docs; Close

## Progress Updates

### 2026-12-12
Closed: EPDTC + façade + tests green on `cip005C-gpy116-equivalence`.

### 2026-12-12
Spawned from CIP-005C Accept; In Progress.


### 2026-12-12 (Compression)
Distilled into formal docs: [docs/optimisers.md](../docs/optimisers.md), [docs/python-facade.md](../docs/python-facade.md), and related tutorials / capability matrix. Marked `compressed: true`.

## References

- GPy `v1.16.0` `GPy/inference/latent_function_inference/expectation_propagation.py` (`EPDTC`)
- [CIP-0033](./cip0033.md), [CIP-0036](./cip0036.md)

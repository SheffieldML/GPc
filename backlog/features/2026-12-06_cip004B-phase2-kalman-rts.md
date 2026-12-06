---
id: "2026-12-06_cip004B-phase2-kalman-rts"
title: "CIP-004B Phase 2: Kalman filter, RTS smoother, COptimisable StateSpace"
status: "Completed"
priority: "High"
created: "2026-12-06"
last_updated: "2026-12-06"
category: "features"
related_cips: ["004B"]
owner: "Neil Lawrence"
dependencies: ["2026-12-06_cip004B-phase1-sde-markov"]
tags:
- backlog
- inference
- kalman
- gpy
- cip004B
---

# Task: CIP-004B Phase 2 — Kalman / RTS + `CStateSpace`

## Description

Implement \(O(N)\) forward Kalman filtering with analytic hyperparameter gradients and RTS smoothing, wrapped as `CStateSpace` (`COptimisable` + stream I/O).

## Acceptance Criteria

- [x] Forward filter log-likelihood and gradients pass `checkGradients`
- [x] For Markov kernels (`Exponential`, `Matern32`, `Matern52`), log-likelihood and posterior mean/var match dense `CGp` within `ndlutil::MATCHTOL`
- [x] RTS smoother returns training and test posterior mean/variance

## Implementation Notes

- Port the regular (non-SVD) path from GPy `state_space_main.py`; defer Cython/SVD variants.
- Measurement noise is likelihood-owned (`likelihood.variance`).
- Delivered as `CStateSpace.h` / `CStateSpace.cpp` with `ndlsde::discretiseStationaryGrad`; verified by `./testStateSpace`.

## Related

- CIP: 004B

## Progress Updates

### 2026-12-06

Task created from accepted CIP-004B.

### 2026-12-06

Implemented continuous-discrete Kalman + RTS + analytic grads; `testStateSpace` green (Exp / Matern32 / Matern52 vs dense `CGp`, FD gradient check, predict). Status → Completed.

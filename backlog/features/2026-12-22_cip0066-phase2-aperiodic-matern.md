---
id: "2026-12-22_cip0066-phase2-aperiodic-matern"
title: "CIP-0066 Phase 2: AperiodicMatern32/52 kernels"
status: "Completed"
priority: "Medium"
created: "2026-12-22"
last_updated: "2026-12-23"
category: "features"
related_cips: ["0066"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- gpy
- "1.20"
- kernel
- matern
---

# Task: CIP-0066 Phase 2: AperiodicMatern32/52 kernels

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

Add the aperiodic Matérn 3/2 and 5/2 kernels that GPy CIP-001C upstreams (PeerJ CS 2:e50) as `CKern` subclasses, with a `gpc.kern` façade, matching GPy's parameterisation and names.

## Acceptance Criteria

- [x] `CKern` subclasses with `compute`, diagonal, parameter gradients and input gradients; `checkGradients` passes
- [x] Stream I/O round-trip (`writeParamsToStream` / `readParamsFromStream`) and `equals` within `ndlutil::MATCHTOL`
- [x] `gpc.kern` constructors named to match GPy; usable inside compound kernels
- [x] Parity against GPy's implementation (covariance and gradients) within `MATCHTOL` on fixed inputs
- [x] Capability-matrix row moves to `ok`

## Implementation Notes

Read GPy CIP-001C and its implementation for the exact parameterisation before writing code. GPy CIP-001C is In Progress; if GPy moves it to 1.20.x at the 2027-01-11 checkpoint, this task can still land, but the matrix row becomes `deferred (1.20.x)` for the 0.2.0 gate.

## Related

- CIP: 0066
- GPy CIP-001C

## Progress Updates

### 2026-12-22

Task created with Ready status after CIP-0066 Accepted.

### 2026-12-23

Completed. `CAperiodicMaternKern` (with `CAperiodicMatern32Kern` / `CAperiodicMatern52Kern`) holds a Matern kernel and a periodic Matern kernel and returns their difference, as GPy's `AperiodicMatern32/52` do; variance and lengthscale are shared, and the period, `n_freq`, `lower` and `upper` belong to the periodic part. `testGpyPhase2Kern` checks the identity, symmetry, PSD, stream round-trip with `equals`, copy/clone, guards, and finite-difference parameter and input gradients. `gpc.kern.AperiodicMatern32/52` are registered in `wrap_gp.cpp`, work inside sums and train in `GPRegression`. The parity tests in `test_cip004a_phase2_gpy_parity.py` pass against the GPy 1.20 checkout (values, Kdiag and gradients for four parameter sets) and skip on GPy 1.16rc2.

The complement K - K_p is positive semidefinite only for inputs inside `[lower, upper]`; outside it the matrix can be indefinite, in GPy as in `gpc`. The PSD checks use points inside the interval.


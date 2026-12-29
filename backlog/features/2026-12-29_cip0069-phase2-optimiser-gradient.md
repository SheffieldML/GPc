---
id: "2026-12-29_cip0069-phase2-optimiser-gradient"
title: "CIP-0069 Phase 2: optimiser-vector gradient and checkgrad for dense and sparse regression"
status: "In Progress"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0069", "0060"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- python
- gradients
- checkgrad
- wheels
---

# Task: CIP-0069 Phase 2: optimiser-vector gradient and checkgrad for dense and sparse regression

## Description

Expose the gradient that matches `opt_params()` and check it on every wheel. This does not depend on Phase 1 and would guard against another error like #285.

## Acceptance Criteria

- [x] `CGp::getOptParamNames` has the length of `getOptNumParams` under fixes, ties, learnt scales, mean functions and each inducing family
- [x] `log_likelihood_gradient()` returns shape `(P,)` on `GPRegression` and `SparseGPRegression`
- [x] `StateSpace.log_likelihood_gradient()` returns `(P,)`, with `opt_params()` and `set_opt_params()` added
- [x] `checkgrad` is a model method with GPy's signature and return value
- [x] Finite-difference tests cover dense, DTC, FITC, DTCVAR and PEP at M=100 and M=200, entry by entry, in the wheel test step on every platform; PITC is checked in `testCGp`
- [x] With #285 reverted locally, the M=100 test fails

## Implementation Notes

The tests set their own tolerance and do not rely on the `checkgrad` default, which is the subject of `2026-12-29_checkgrad-tolerance`.

## Related

- CIP: 0069, 0060
- PR: #285

## Progress Updates

### 2026-12-29

Implemented, on top of the CIP-0069 branch. Set to Completed once the wheel tests pass on every platform and the pull request is merged.

- A well-conditioned M=100 model does not detect #285: with the fix reverted its error is below 1e-9. With `K_uu` at a condition number of about 1e11 the errors are 1e-7 to 3e-6, against 3e-10 with the fix, so the tests include both.
- `getRawOptParams` and `setRawOptParams` counted tied followers and ran past the vector. Fixed here, with tests.
- Near-singular `K_uu` gets jitter that scales with the variance and is not differentiated, giving about 5e-7 in the variance entry. The tests stay below that range.

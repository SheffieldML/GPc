---
id: "2026-12-29_cip0069-phase2-optimiser-gradient"
title: "CIP-0069 Phase 2: optimiser-vector gradient and checkgrad for dense and sparse regression"
status: "Ready"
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

- [ ] `CGp::getOptParamNames` has the length of `getOptNumParams` under fixes, ties, learnt scales, mean functions and each inducing family
- [ ] `log_likelihood_gradient()` returns shape `(P,)` on `GPRegression` and `SparseGPRegression`
- [ ] `StateSpace.log_likelihood_gradient()` returns `(P,)`, with `opt_params()` and `set_opt_params()` added
- [ ] `checkgrad` is a model method with GPy's signature and return value
- [ ] Finite-difference tests cover dense, DTC, FITC, DTCVAR and PITC at M=100 and M=200, entry by entry, in the wheel test step on every platform
- [ ] With #285 reverted locally, the M=100 test fails

## Implementation Notes

The tests set their own tolerance and do not rely on the `checkgrad` default, which is the subject of `2026-12-29_checkgrad-tolerance`.

## Related

- CIP: 0069, 0060
- PR: #285

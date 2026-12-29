---
id: "002A"
title: "Python users can read and check the gradients GPc trains with"
status: "Ready"
priority: "Medium"
created: "2026-12-29"
last_updated: "2026-12-29"
related_tenets: ["assert-and-verify", "ecosystem-interoperability", "compose-through-interfaces", "flexibility-with-performance"]
stakeholders: ["maintainers", "GPy users", "GPy2 developers"]
tags: ["python", "gradients", "verification", "sparse", "svgp", "facade"]
---

# REQ-002A: Python users can read and check the gradients GPc trains with

## Description

From an installed `gpc`, a user can read the analytic gradient of the training objective for dense, sparse and stochastic variational GP regression, tell which parameter each entry belongs to, and compare it with finite differences or another implementation.

Today only `StateSpace` exposes its gradient. For the other models the gradient can be checked only from C++, so a published wheel cannot be checked on the user's machine, and gradients cannot be compared with GPy or GPy2 from one script.

**Why this matters.** Assert Invariants and Verify Against Reference says that a gradient that disagrees should not ship. `GPyc` 0.1.1 shipped with sparse gradients in error by up to about 5e-4 (#285), and the Python suite had no way to look at them. Interoperate With the GP Ecosystem, and rule 8 of [`docs/target-architecture.md`](../docs/target-architecture.md), ask for gradients recorded as shared fixtures with GPy2.

**Who benefits.** Maintainers validating wheels; GPy2 developers cross-checking autodiff; users driving GPc objectives with their own optimiser.

## Acceptance Criteria

- [ ] The gradient of the training objective is readable from Python for dense GP regression, sparse GP regression and SVGP
- [ ] Every entry can be matched to a named parameter, and the documentation states its sign and the coordinate it is taken in
- [ ] Gradients are available in natural units under GPy-aligned names, and agree with GPy 1.20 for the same model without relying on parameter order
- [ ] In natural units, every stored parameter has an entry, including fixed parameters and each tied member; in the optimiser vector, fixed parameters are absent and a tie group appears once
- [ ] A gradient check with GPy's `checkgrad` interface is available on the model
- [ ] Gradients read from Python pass finite-difference checks made only through the public Python API, including on installed wheels
- [ ] The checks cover sparse models with 128 or fewer inducing points and with more, at a tolerance that would have caught #285
- [ ] A model whose gradient is not available raises a typed error or lacks the method; it never returns a partial vector without saying so
- [ ] Training speed is unchanged when gradients are not requested
- [ ] Non-goals are explicit: `paramz`-style `param.gradient` attributes; Python callbacks inside the objective or gradient; gradients for GP-LVM, MRD, deep GP and classification models in the first delivery

## Notes (Optional)

This extends [REQ-0008](./req0008_gpy-like-parameter-access.md) (parameter access) and [REQ-000E](./req000E_gpy-facing-python-facade.md) (Python façade), both already delivered.

## References

- **Related Tenets**: assert-and-verify, ecosystem-interoperability, compose-through-interfaces, flexibility-with-performance
- **External Links**: GPy `Model.checkgrad`, `Model.objective_function_gradients`

## Progress Updates

### 2026-12-29 (CIP-0069 Accepted)

CIP-0069 Accepted and backlog tasks created. Status → Ready.

### 2026-12-29

Requirement created with Proposed status, following the DTRANSR precision fix (#285).

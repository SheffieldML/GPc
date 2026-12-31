---
id: "2026-12-29_cip0069-phase3-natural-gradients"
title: "CIP-0069 Phase 3: gradients by parameter name in natural units"
status: "Completed"
priority: "Medium"
created: "2026-12-29"
last_updated: "2026-12-31"
category: "features"
related_cips: ["0069", "0014", "0050"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_cip0069-phase1-parameter-tree", "2026-12-29_cip0069-phase2-optimiser-gradient"]
tags:
- backlog
- python
- gradients
- gpy
---

# Task: CIP-0069 Phase 3: gradients by parameter name in natural units

## Description

Add `parameter_gradients()` for dense and sparse regression: the partial derivative for every stored value, including fixed parameters and each tied member. Ties, fixes and transforms apply only in the projection to the optimiser vector.

## Acceptance Criteria

- [x] Names and shapes match the leaves of `parameter_tree()`
- [x] Agrees with GPy 1.20 by leaf name for dense and sparse models, including one with a tie and a fix
- [x] Projecting it with transforms, ties and fixes gives `log_likelihood_gradient()`
- [x] Evaluate, perturb, restore, re-evaluate gives the same gradient
- [x] A prior on a tied parameter is shown to count once or per member, and any difference from GPy is fixed or documented

## Implementation Notes

`CGp::updateG` fills `g_param` for every kernel parameter, already multiplied by the transform derivative. Compare with `m.gradient` in GPy when there are no priors, and with `-m.objective_function_gradients()` when there are.

## Progress Updates

### 2026-12-30

Implemented.

- The gradients that GPc trains with were wrong for sparse models with a prior on a kernel parameter. Fixed here, with tests:
  - With inducing points, the prior's gradient was added twice.
  - With weight-space and Hermite inducing it was left out, and with white-noise and Green's inducing it missed the transform's factor.
  - `CComponentKern` had no `addPriorGrad`, so gradients that add priors separately lost those of sums and products.
- GPc counts a prior once for each tied member that has one; GPy requires the members to share the prior and counts it once. The difference is documented, as changing it would alter the objective of existing models. A prior on one member gives GPy's objective.
- Sparse EP does not use `beta`, so its gradient is zero. After a switch to EP it could keep the value from an earlier evaluation. Fixed here.
- GPy 1.20.0.dev0 caches `MLP` gradients without regard to `dL_dK`, so they are out of date after a change to the noise variance alone. The parity test changes the kernel afterwards to clear them.

### 2026-12-31

Merged in #303 with the wheel tests passing on every platform. The GPy `MLP` caching fault noted above is fixed in GPy #1439.

## Related

- CIP: 0069, 0014, 0050

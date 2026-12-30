---
id: "2026-12-29_cip0069-phase3-natural-gradients"
title: "CIP-0069 Phase 3: gradients by parameter name in natural units"
status: "Ready"
priority: "Medium"
created: "2026-12-29"
last_updated: "2026-12-29"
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

- [ ] Names and shapes match the leaves of `parameter_tree()`
- [ ] Agrees with GPy 1.20 by leaf name for dense and sparse models, including one with a tie and a fix
- [ ] Projecting it with transforms, ties and fixes gives `log_likelihood_gradient()`
- [ ] Evaluate, perturb, restore, re-evaluate gives the same gradient
- [ ] A prior on a tied parameter is shown to count once or per member, and any difference from GPy is fixed or documented

## Implementation Notes

`CGp::updateG` fills `g_param` for every kernel parameter, already multiplied by the transform derivative. Compare with `m.gradient` in GPy when there are no priors, and with `-m.objective_function_gradients()` when there are.

## Related

- CIP: 0069, 0014, 0050

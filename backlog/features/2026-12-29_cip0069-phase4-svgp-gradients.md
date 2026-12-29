---
id: "2026-12-29_cip0069-phase4-svgp-gradients"
title: "CIP-0069 Phase 4: SVGP gradients in Python"
status: "Ready"
priority: "Medium"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0069", "002A"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_cip0069-phase1-parameter-tree", "2026-12-29_cip0069-phase2-optimiser-gradient"]
tags:
- backlog
- python
- gradients
- svgp
---

# Task: CIP-0069 Phase 4: SVGP gradients in Python

## Description

Give `CSvgp` / `SVGP` a parameter vector and both gradient views, with the variational distribution held fixed.

## Acceptance Criteria

- [ ] `opt_params()`, `set_opt_params()` and `opt_param_names()` on `CSvgp`
- [ ] `elbo_gradient()` and `parameter_gradients()`, for the full batch and for a minibatch
- [ ] The average of minibatch gradients over an even partition equals the full-batch gradient
- [ ] Docstrings say that q is held fixed and its parameters are left out
- [ ] Finite-difference tests at M=100 and M=200

## Implementation Notes

`CSvgp::objectiveGradBatch` appends variational gradients in Cholesky mode; return only the first `getOptNumParams()` entries.

## Related

- CIP: 0069, 002A

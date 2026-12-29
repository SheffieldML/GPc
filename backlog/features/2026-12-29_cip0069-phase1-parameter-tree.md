---
id: "2026-12-29_cip0069-phase1-parameter-tree"
title: "CIP-0069 Phase 1: complete the Python parameter tree"
status: "Ready"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0069", "005F"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- python
- gradients
- parameter-tree
---

# Task: CIP-0069 Phase 1: complete the Python parameter tree

## Description

`gpc.core.ParameterTree` has a leaf named `rbf.lengthscale` that holds the inverse squared lengthscale (1.5625 for a lengthscale of 0.8). `GPRegression` trees have no noise leaf, and `SparseGPRegression` and `CSvgp` have no tree. Natural-unit gradients take their names and shapes from the leaves, so these come first.

## Acceptance Criteria

- [ ] Every leaf value is in the units its name states, checked against GPy 1.20 for the kernels both share
- [ ] Trees include noise, inducing and mean-function leaves
- [ ] `SparseGPRegression` and `CSvgp` have `parameter_tree()`
- [ ] `flatten()` is unchanged and still equals `opt_params()`
- [ ] Release notes state that leaf values change

## Implementation Notes

Use the value conversions of CIP-0014 rather than adding new ones. `unflatten()` returns values by leaf name too, so check its units.

## Related

- CIP: 0069, 005F

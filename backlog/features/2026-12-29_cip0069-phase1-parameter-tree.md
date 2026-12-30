---
id: "2026-12-29_cip0069-phase1-parameter-tree"
title: "CIP-0069 Phase 1: complete the Python parameter tree"
status: "In Progress"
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

- [x] Every leaf value is in the units its name states, checked against GPy 1.20 for the kernels both share
- [x] Trees include noise, inducing and mean-function leaves
- [x] `SparseGPRegression` and `CSvgp` have `parameter_tree()`
- [x] `flatten()` is unchanged and still equals `opt_params()`
- [x] Release notes state that leaf values change

## Implementation Notes

Use the value conversions of CIP-0014 rather than adding new ones. `unflatten()` returns values by leaf name too, so check its units.

## Related

- CIP: 0069, 005F

## Progress Updates

### 2026-12-29

Implemented. Set to Completed once the wheel tests pass on every platform and the pull request is merged.

- The gaps were wider than described. Only kernels with a parameter block had leaves, so `Matern32`, `Linear` and most others gave an empty tree, and a model's fixes and ties were not shown. The snapshot is now built from the kernel's parameter list.
- `sde_RatQuad` could not be used in a model, because its `power` path was not recognised. Fixed here.
- `RatQuad` and `MLP` leaves match GPy by value, but the kernels are defined differently: GPc's `RatQuad` with lengthscale `l` is GPy's with `l * sqrt(power)`, and the `MLP` covariances differ by a factor of pi/2. CIP-0070 brings them into line.

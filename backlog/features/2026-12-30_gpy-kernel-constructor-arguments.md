---
id: "2026-12-30_gpy-kernel-constructor-arguments"
title: "Accept GPy's remaining kernel constructor arguments"
status: "Proposed"
priority: "Medium"
created: "2026-12-30"
last_updated: "2026-12-30"
category: "features"
related_cips: ["0070", "0038"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- python
- kernels
- gpy
---

# Task: Accept GPy's remaining kernel constructor arguments

## Description

CIP-0070 compared the constructors of the kernels GPc shares with GPy 1.20. These calls work in GPy and raise an error in GPc:

- A vector of lengthscales or weight variances with `ARD=True`: `RBF`, `Matern32`, `Matern52`, `RatQuad`, `MLP`
- `ARD=True`: `Exponential`, `OU`, `ExpQuad`, `Cosine`, `Sinc`, `ExpQuadCosine`, `Integral`, `Integral_Limits`
- `variances`: `Linear` (GPc has `variance`, and names the leaf `variance` too)
- `W` and `kappa`: `Coregionalize`
- `X`: `sde_Linear`

None gives a wrong answer silently.

## Acceptance Criteria

- [ ] Vector ARD values are accepted and give GPy's covariance
- [ ] `Linear` accepts `variances`
- [ ] `Coregionalize` accepts `W` and `kappa`
- [ ] Each remaining difference is either supported or listed in the documentation

## Implementation Notes

GPc's ARD kernels store a shared width and one input scale in (0, 1) per dimension, so vector lengthscales need a convention for the shared width.

## Related

- CIP: 0070, 0038

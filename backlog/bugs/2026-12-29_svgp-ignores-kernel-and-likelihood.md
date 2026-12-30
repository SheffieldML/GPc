---
id: "2026-12-29_svgp-ignores-kernel-and-likelihood"
title: "SVGP silently ignores a kernel object and the likelihood"
status: "Completed"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-30"
category: "bugs"
related_cips: ["005C", "002A"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- python
- svgp
- gpy
---

# Task: SVGP silently ignores a kernel object and the likelihood

## Description

`gpc.models.SVGP` accepts GPy's signature, but if `kernel` is not a string it uses `"rbf"` and gives no warning. The user gets a different model from the one they asked for:

```python
m = gpc.models.SVGP(X, Y, Z, kernel=gpc.kern.Matern32(1, 2.0, 0.3))
m.kernel_type                              # 'rbf'
m.parameter_tree()["rbf.lengthscale"]      # [1.]
```

`likelihood`, `Y_metadata`, `batchsize` and `num_latent_functions` are also discarded silently, so `likelihood="bernoulli"` fits a Gaussian model. GPyc 0.1.0 to 0.1.2 are affected.

`CSvgp` raises `TypeError` for a kernel object, which is the safer behaviour. It adds a bias kernel to every named kernel, which its docstring does not say.

## Acceptance Criteria

- [x] `SVGP` uses the kernel object it is given, with its parameter values, or raises
- [x] Arguments that are not supported raise when they are set to anything but the default
- [x] The added bias kernel is documented, or not added when a kernel object is given
- [x] Tests cover each case, and the release notes state the change

## Implementation Notes

- `GPRegression` already builds C++ kernels from `to_parts()`; `PyCSvgp` can use the same builder.
- Raising in the short term is a small change and could ship before kernel objects are supported.

## Progress Updates

### 2026-12-30

`SVGP` now raises for each of these. Supporting kernel objects and other likelihoods is separate work, not started.

## Related

- CIP: 005C, 002A

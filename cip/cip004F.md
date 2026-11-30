---
author: "Neil Lawrence"
created: "2026-11-30"
id: "004F"
last_updated: "2026-11-30"
status: "Proposed"
compressed: false
related_requirements: ["0006", "001B", "000E"]
related_cips: ["000D", "003A", "004A", "004E"]
tags:
- cip
- multioutput
- mixed-noise
- likelihoods
- gpy
- parity
title: "Mixed-noise multi-output likelihoods (MixedNoise and GPRegressionMixedNoise)"
---

# CIP-004F: Mixed-noise multi-output likelihoods (`MixedNoise` and `GPRegressionMixedNoise`)

> CIPs describe HOW to achieve requirements (WHAT). This CIP extends [REQ-0006](../requirements/req0006_multioutput-covariance.md) and [REQ-001B](../requirements/req001B_gpy-aligned-likelihood-zoo.md) to support per-output observation likelihoods matching GPy's `MixedNoise` and `GPRegressionMixedNoise`.

## Status

- [x] Proposed - Initial idea documented
- [ ] Accepted - Approved, ready to start work
- [ ] In Progress - Actively being implemented
- [ ] Implemented - Work complete, awaiting verification
- [ ] Closed - Verified and complete
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

In multi-output GP modelling (`gpc.util.multioutput.build_XY`, ICM/LCM, or [CIP-004A](./cip004A.md) Phase 5 combinators), different outputs frequently have different observation noise variances or even different likelihood families (e.g. one Gaussian channel and one Poisson or Bernoulli channel). Today GPc's `GPCoregionalizedRegression` uses a single `CNoise` across all rows (with `IndexWhite` as a kernel-side workaround for Gaussian heteroscedastic outputs).

This CIP adds a `CMixedNoise` (`CNoise` composite) that dispatches each datum to its output-indexed child `CNoise`, along with `gpc.likelihoods.MixedNoise` and `gpc.models.GPRegressionMixedNoise`.

## Motivation

- **Compose Through Interfaces**: `CMixedNoise` is a `CNoise` subclass holding a `std::vector<CNoise*>` indexed by output metadata, so exact Gaussian, Laplace, EP, and SVGP inference work without special-casing multi-output noise inside `CGp` or `CSvgp`.
- **Interoperate With the GP Ecosystem**: Matches `GPy.likelihoods.MixedNoise` and `GPy.models.GPRegressionMixedNoise` directly.
- **Assert Invariants and Verify Against Reference**: Index bounds (`0 <= output_idx < num_outputs`) are enforced with `BOUNDCHECK`, and gradients are verified via `checkGradients` and GPy `v1.16.0rc2` parity tests.

## Detailed Description

### 1. C++ `CMixedNoise`

- Subclasses `CNoise` and holds child `CNoise*` objects (one per output channel) plus an integer output-index vector `output_index` of length \(N\).
- **Gaussian-only fast path**: When all children are `CGaussianNoise`, exposes a per-datum diagonal noise variance vector so exact FTC / DTCVAR inference remains closed-form.
- **General non-Gaussian path**: Dispatches `logDensity`, 1st/2nd/3rd derivatives, and parameter gradient accumulation per row to the corresponding child `CNoise`, enabling mixed Gaussian + non-Gaussian outputs under Laplace, EP, and SVGP.
- **Parameter paths**: Exposes child parameters under `mixed_noise.Gaussian_noise_0.variance`, `mixed_noise.Gaussian_noise_1.variance`, etc. (matching GPy's naming convention).
- **Stream I/O**: Serialises child count, child `CNoise` blocks, and output-index metadata.

### 2. Python Façade

- `gpc.likelihoods.MixedNoise(likelihoods_list)`
- `gpc.models.GPRegressionMixedNoise(X_list, Y_list, kernel=..., likelihoods_list=...)` (stacks via `build_XY`, constructs `MixedNoise`, and attaches `output_index` metadata).

## Implementation Plan

1. **Phase 1 — `CMixedNoise` (Gaussian channels)**: Implement `CMixedNoise`, exact Gaussian diagonal-noise path, parameter paths, and stream I/O.
2. **Phase 2 — General non-Gaussian dispatch**: Wire row-wise dispatch into Laplace, EP, and SVGP oracles.
3. **Phase 3 — Python façade & GPy parity tests**: Expose `MixedNoise` and `GPRegressionMixedNoise` and verify against GPy `v1.16.0rc2`.

## Backward Compatibility

- Purely additive; `GPCoregionalizedRegression` and `IndexWhite` remain unchanged.

## Testing Strategy

- C++ `checkGradients` on both all-Gaussian and mixed Gaussian/Bernoulli/Poisson configurations.
- Python parity tests comparing `GPRegressionMixedNoise` log-likelihood, gradients, and predictions against GPy `v1.16.0rc2` within `ndlutil::MATCHTOL`.

## Related Requirements

- [REQ-0006](../requirements/req0006_multioutput-covariance.md)
- [REQ-001B](../requirements/req001B_gpy-aligned-likelihood-zoo.md)
- [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md)

## Implementation Status

- [ ] Phase 1: `CMixedNoise` with exact Gaussian multi-output path
- [ ] Phase 2: Row-wise non-Gaussian dispatch for Laplace / EP / SVGP
- [ ] Phase 3: `gpc.likelihoods.MixedNoise`, `gpc.models.GPRegressionMixedNoise`, and GPy parity tests

## References

- GPy `v1.16.0rc2`: `GPy/likelihoods/mixed_noise.py`, `GPy/models/gp_regression_mixed_noise.py`
- [CIP-000D](./cip000D.md) — Multi-output coregionalisation
- [CIP-003A](./cip003A.md) — GPy-aligned likelihood zoo

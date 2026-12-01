---
author: "Neil Lawrence"
created: "2026-11-30"
id: "004F"
last_updated: "2026-12-01"
status: "Closed"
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
title: "Mixed-noise multi-output likelihoods (MixedNoise and MultioutputLikelihood)"
---

# CIP-004F: Mixed-noise multi-output likelihoods (`MixedNoise` and `MultioutputLikelihood`)

> CIPs describe HOW to achieve requirements (WHAT). This CIP extends [REQ-0006](../requirements/req0006_multioutput-covariance.md) and [REQ-001B](../requirements/req001B_gpy-aligned-likelihood-zoo.md) to support per-output observation likelihoods matching GPy's `MixedNoise` and `MultioutputLikelihood`.

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work (2026-12-01)
- [x] In Progress - Actively being implemented (2026-12-01)
- [x] Implemented - Work complete, awaiting verification (2026-12-01)
- [x] Closed - Verified and complete (2026-12-01, PR #183 merged)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

Checked against `GPy` `v1.16.0rc2`:

- `GPy.likelihoods.MixedNoise(likelihoods_list, name="mixed_noise")` combines one likelihood per output. Its source comment says it "only works for using a list of gaussians" in this release, so GPy's mixed noise is **Gaussian-only**.
- `GPy.likelihoods.MultioutputLikelihood(MixedNoise)` is the likelihood used by `GPy.models.MultioutputGP` (`models/multioutput_gp.py`).
- **`GPRegressionMixedNoise` does not exist** in GPy `v1.16.0rc2`, so the first draft of this CIP was wrong to name it.
- The correlated multi-output model that GPy's documentation recommends for ICM/LCM is `GPCoregionalizedRegression`, which GPc already has.

This CIP adds `CMixedNoise` in C++ and `gpc.likelihoods.MixedNoise` / `gpc.likelihoods.MultioutputLikelihood` in Python. Phase 1 matches GPy exactly (Gaussian channels). Non-Gaussian channels are a GPc extension beyond GPy and are kept as a separate phase.

## Motivation

- **Compose Through Interfaces**: `CMixedNoise` is a `CNoise` subclass that holds one child `CNoise` per output, so exact, Laplace, EP and SVGP inference work without special cases in `CGp` or `CSvgp`.
- **Interoperate With the GP Ecosystem**: Matches `GPy.likelihoods.MixedNoise` and `MultioutputLikelihood` for the Gaussian case.
- **Assert Invariants and Verify Against Reference**: Output indices are checked with `BOUNDCHECK`, gradients with `checkGradients`, and Phase 1 against GPy `v1.16.0rc2`.

## Detailed Description

### 1. C++ `CMixedNoise`

- Holds child `CNoise*` objects, one per output, and an integer `output_index` vector of length \(N\).
- **Gaussian path (Phase 1, GPy parity)**: when all children are `CGaussianNoise`, expose a per-datum diagonal noise vector so exact FTC / DTCVAR inference stays closed-form.
- **Non-Gaussian path (Phase 2, GPc extension)**: group rows by `output_index` and dispatch `logDensity`, 1st to 3rd derivatives and parameter gradients per output channel (contiguous slices rather than per-datum branching, keeping the path vector- and accelerator-friendly), for Laplace, EP and SVGP.
- **Parameter paths**: child parameters are named by output and noise family, for example `mixed_noise.Gaussian_noise_0.variance`, in line with GPy's `Gaussian_noise` naming. Confirm the exact GPy path string against `GPy` before fixing it.
- **Stream I/O**: child count, child blocks and output-index metadata, under a versioned key.

### 2. Python façade

- `gpc.likelihoods.MixedNoise(likelihoods_list)`
- `gpc.likelihoods.MultioutputLikelihood(likelihoods_list)`, for use with GPc's multi-output models.
- Stacking stays with `gpc.util.multioutput.build_XY`. Passing `likelihood=MixedNoise(...)` to `gpc.models.GPCoregionalizedRegression` is the GPc route to GPy-style mixed-noise regression. Confirm the GPy-side combination in `GPy/models/gp_coregionalized_regression.py` before implementing.

## Implementation Plan

1. **Phase 1 — `CMixedNoise` Gaussian path**: `CMixedNoise`, the diagonal-noise path, parameter paths, stream I/O, and GPy parity for the Gaussian case.
2. **Phase 2 — Non-Gaussian row dispatch** (GPc extension): Laplace, EP and SVGP support for mixed families, with its own reference that is not GPy.
3. **Phase 3 — Python façade and tests**: `MixedNoise`, `MultioutputLikelihood`, and the `GPCoregionalizedRegression` integration, verified against GPy `v1.16.0rc2`.

## Backward Compatibility

- Purely additive; `GPCoregionalizedRegression` and `IndexWhite` are unchanged.

## Testing Strategy

- C++ `checkGradients` on all-Gaussian and mixed Gaussian/Bernoulli/Poisson configurations.
- Python parity against GPy `v1.16.0rc2` for the Gaussian `MixedNoise` and `MultioutputGP`: log-likelihood, gradients and predictions within `ndlutil::MATCHTOL`.

## Related Requirements

- [REQ-0006](../requirements/req0006_multioutput-covariance.md)
- [REQ-001B](../requirements/req001B_gpy-aligned-likelihood-zoo.md)
- [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md)

## Implementation Status

- [ ] Phase 1: `CMixedNoise` Gaussian path with GPy parity
- [ ] Phase 2: Non-Gaussian row dispatch (GPc extension)
- [ ] Phase 3: Python façade and `GPCoregionalizedRegression` integration

## References

- GPy `v1.16.0rc2`: `GPy/likelihoods/mixed_noise.py`, `GPy/likelihoods/multioutput_likelihood.py`, `GPy/models/multioutput_gp.py`
- [CIP-000D](./cip000D.md) — Multi-output coregionalisation
- [CIP-003A](./cip003A.md) — GPy-aligned likelihood zoo

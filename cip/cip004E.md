---
author: "Neil Lawrence"
created: "2026-11-30"
id: "004E"
last_updated: "2026-11-30"
status: "Proposed"
compressed: false
related_requirements: ["001B", "0019", "000E"]
related_cips: ["003A", "0031", "001D"]
tags:
- cip
- likelihoods
- link-functions
- noise
- gpy
- parity
title: "Remaining GPy likelihoods and composable link functions"
---

# CIP-004E: Remaining GPy likelihoods and composable link functions

> CIPs describe HOW to achieve requirements (WHAT). This CIP extends [REQ-001B](../requirements/req001B_gpy-aligned-likelihood-zoo.md) and [REQ-0019](../requirements/req0019_nonconjugate-inference-ep-laplace.md) to complete GPy `v1.16.0rc2`'s scalar likelihood catalogue and composable link functions.

## Status

- [x] Proposed - Initial idea documented
- [ ] Accepted - Approved, ready to start work
- [ ] In Progress - Actively being implemented
- [ ] Implemented - Work complete, awaiting verification
- [ ] Closed - Verified and complete
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

[CIP-003A](./cip003A.md) delivered 9 scalar likelihoods (`Gaussian`, `Bernoulli`, `SkewGaussian`, `SkewExponential`, `StudentT`, `Poisson`, `Binomial`, `Exponential`, `Gamma`) and [CIP-003E](./cip003E.md) added multiclass `RobustMax` and `Softmax`. Two gaps remain relative to `GPy.likelihoods`:

1. **Missing scalar families**: `LogGaussian`, `Weibull`, `NegativeBinomial`, and `Beta`.
2. **Composable link functions**: In GPy, likelihoods accept a `gp_link` object (`Identity`, `Log`, `Log_ex_1`, `Probit`, `Logit`, `Heaviside`, `Cloglog`), whereas GPc currently hard-codes one link per `CNoise` subclass (e.g. probit for `Bernoulli`, log for `Poisson`).

This CIP introduces a lightweight `CLinkFunction` contract in C++ (with default links matching current behaviour) and adds the remaining four scalar likelihoods to `CNoise` and `gpc.likelihoods`.

## Motivation

- **Compose Through Interfaces**: Separating the link function \(g(f)\) from the observation density \(p(y \mid g(f))\) avoids multiplying `CNoise` subclasses (e.g. logit vs. probit Bernoulli, `Log` vs. `Log_ex_1` Poisson).
- **Interoperate With the GP Ecosystem**: Matches `GPy.likelihoods.link_functions` and completes the scalar `GPy.likelihoods` catalogue.
- **Assert Invariants and Verify Against Reference**: Every link derivative (\(g', g'', g'''\)) and likelihood derivative (\(\partial \log p / \partial f, \partial^2, \partial^3, \partial \theta\)) is checked by finite differences and compared against GPy `v1.16.0rc2`.

## Detailed Description

### 1. Composable Link Functions (`CLinkFunction` & `gpc.likelihoods.link_functions`)

Define a small C++ interface `CLinkFunction` providing:
- `transf(f)` = \(g(f)\)
- `dtransf_df(f)` = \(g'(f)\)
- `d2transf_df2(f)` = \(g''(f)\)
- `d3transf_df3(f)` = \(g'''(f)\) (needed for Laplace hyperparameter gradients)

Implementations: `Identity`, `Log`, `Log_ex_1`, `Probit`, `Logit`, `Heaviside`, `Cloglog`.

Existing `CNoise` subclasses keep their current link as the default so all existing models and `.model` files behave identically, while accepting an optional `gp_link` argument in Python (`gpc.likelihoods.Bernoulli(gp_link=gpc.likelihoods.link_functions.Logit())`).

### 2. Remaining Scalar Likelihoods

| GPy class | GPc C++ class | Default link | Parameters |
|-----------|---------------|--------------|------------|
| `LogGaussian` | `CLogGaussianNoise` | `Identity` | `variance` |
| `Weibull` | `CWeibullNoise` | `Log` | `shape` (\(k\)) |
| `NegativeBinomial` | `CNegBinomialNoise` | `Log` | `r` (dispersion) |
| `Beta` | `CBetaNoise` | `Probit` / `Logit` | `scale` |

Each implements the `CNoise` Laplace/EP/SVGP density and derivative oracle contract from [CIP-003A](./cip003A.md), stream serialisation, and CIP-0014 parameter paths.

## Implementation Plan

1. **Phase 1 — `CLinkFunction` interface**: Implement the 7 link functions in C++ with chain-rule helper for 1st/2nd/3rd derivatives; wire optional `gp_link` into `CNoise` and `gpc.likelihoods.link_functions`.
2. **Phase 2 — `LogGaussian`, `Weibull`, `NegativeBinomial`, `Beta`**: Implement C++ `CNoise` subclasses, Laplace/EP/SVGP hooks, stream I/O, and Python wrappers.
3. **Phase 3 — Reference parity tests**: Verify `logpdf`, `dlogpdf_df`, `d2logpdf_df2`, `d3logpdf_df3`, `dlogpdf_dtheta`, and Laplace/SVGP training against GPy `v1.16.0rc2`.

## Backward Compatibility

- Existing likelihood constructors without `gp_link` keep their exact current link and stream format.
- When a non-default link is used, the stream records a versioned `linkType` field.

## Testing Strategy

- C++ finite-difference checks on all link derivatives (1st, 2nd, 3rd) and all four new `CNoise` families.
- Python parity suite comparing `logpdf` and Laplace marginal likelihood / gradients against GPy `v1.16.0rc2` within `ndlutil::MATCHTOL`.

## Related Requirements

- [REQ-001B](../requirements/req001B_gpy-aligned-likelihood-zoo.md)
- [REQ-0019](../requirements/req0019_nonconjugate-inference-ep-laplace.md)
- [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md)

## Implementation Status

- [ ] Phase 1: `CLinkFunction` and `gpc.likelihoods.link_functions`
- [ ] Phase 2: `LogGaussian`, `Weibull`, `NegativeBinomial`, `Beta` in C++ and Python
- [ ] Phase 3: GPy `v1.16.0rc2` parity tests and stream round-trips

## References

- GPy `v1.16.0rc2`: `GPy/likelihoods/link_functions.py`, `GPy/likelihoods/*.py`
- [CIP-003A](./cip003A.md) — GPy-aligned likelihood zoo
- [CIP-0031](./cip0031.md) — Non-conjugate inference (EP / Laplace)

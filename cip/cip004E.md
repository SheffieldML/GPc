---
author: "Neil Lawrence"
created: "2026-11-30"
id: "004E"
last_updated: "2026-12-01"
status: "Closed"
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

> CIPs describe HOW to achieve requirements (WHAT). This CIP extends [REQ-001B](../requirements/req001B_gpy-aligned-likelihood-zoo.md) and [REQ-0019](../requirements/req0019_nonconjugate-inference-ep-laplace.md) to close the scalar likelihood and link-function gap with GPy `v1.16.0rc2`.

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work (2026-12-01)
- [x] In Progress - Actively being implemented (2026-12-01)
- [x] Implemented - Work complete, awaiting verification (2026-12-01)
- [x] Closed - Verified and complete (2026-12-01, PR #182 merged)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

[CIP-003A](./cip003A.md) delivered nine scalar likelihoods (`Gaussian`, `Bernoulli`, `SkewGaussian`, `SkewExponential`, `StudentT`, `Poisson`, `Binomial`, `Exponential`, `Gamma`) and [CIP-003E](./cip003E.md) added multiclass `RobustMax` and `Softmax`.

Checked against `GPy/likelihoods/__init__.py` in `v1.16.0rc2`, GPy has three scalar families that GPc lacks:

- `LogGaussian` (`loggaussian.py`, default link `Identity`, parameter `sigma`)
- `Weibull` (`weibull.py`, default link `Log`, parameter `beta`)
- `LogLogistic` (`loglogistic.py`, default link `Log`, parameter `r`)

GPy does **not** have `NegativeBinomial` or `Beta` likelihoods in `v1.16.0rc2`, so they are removed from this CIP.

GPy's likelihoods take a `gp_link` object. The link classes in `GPy/likelihoods/link_functions.py` are `Identity`, `Probit`, `ScaledProbit`, `Cloglog`, `Log`, `Log_ex_1`, `Reciprocal` and `Heaviside`. GPy has **no `Logit` link**. GPc hard-codes one link per `CNoise` subclass (for example probit for `Bernoulli`, log for `Poisson`), so the gap is real but narrower than the first draft said.

This CIP adds a `CLinkFunction` contract in C++ with the GPy link set and default links matching current GPc behaviour, and adds `LogGaussian`, `Weibull` and `LogLogistic` to `CNoise` and `gpc.likelihoods`.

## Motivation

- **Compose Through Interfaces**: Separating the link \(g(f)\) from the observation density \(p(y \mid g(f))\) avoids multiplying `CNoise` subclasses, for example `Bernoulli` with `Probit` versus `ScaledProbit(nu)`, or `Poisson` with `Log` versus `Log_ex_1`.
- **Interoperate With the GP Ecosystem**: Matches `GPy.likelihoods.link_functions` and closes the scalar `GPy.likelihoods` gap.
- **Assert Invariants and Verify Against Reference**: Each link derivative (\(g', g'', g'''\)) and likelihood derivative is checked by finite differences and against GPy `v1.16.0rc2`.

## Detailed Description

### 1. Composable link functions (`CLinkFunction` and `gpc.likelihoods.link_functions`)

A C++ interface `CLinkFunction` with:
- `transf(f)` = \(g(f)\)
- `dtransf_df(f)`, `d2transf_df2(f)`, `d3transf_df3(f)` (the third derivative is needed for Laplace hyperparameter gradients)

Implementations, matching GPy: `Identity`, `Probit`, `ScaledProbit(nu)`, `Cloglog`, `Log`, `Log_ex_1`, `Reciprocal`, `Heaviside`.

Existing `CNoise` subclasses keep their current link as the default. Python accepts an optional `gp_link` argument, for example `gpc.likelihoods.Bernoulli(gp_link=gpc.likelihoods.link_functions.ScaledProbit(nu=100))`.

### 2. Remaining scalar likelihoods

| GPy class (`v1.16.0rc2`) | GPc C++ class | Default link | Parameters |
|--------------------------|---------------|--------------|------------|
| `LogGaussian` | `CLogGaussianNoise` | `Identity` | `sigma` |
| `Weibull` | `CWeibullNoise` | `Log` | `beta` (shape) |
| `LogLogistic` | `CLogLogisticNoise` | `Log` | `r` |

Each implements the `CNoise` Laplace/EP/SVGP density and derivative contract from [CIP-003A](./cip003A.md), stream serialisation, and CIP-0014 parameter paths.

## Implementation Plan

1. **Phase 1 — `CLinkFunction`**: The eight GPy link functions in C++ with a chain-rule helper for 1st to 3rd derivatives; optional `gp_link` on `CNoise` and `gpc.likelihoods.link_functions`.
2. **Phase 2 — `LogGaussian`, `Weibull`, `LogLogistic`**: C++ `CNoise` subclasses, Laplace/EP/SVGP hooks, stream I/O, Python wrappers.
3. **Phase 3 — Reference parity**: `logpdf`, `dlogpdf_df`, `d2logpdf_df2`, `d3logpdf_df3`, `dlogpdf_dtheta` and Laplace/SVGP training against GPy `v1.16.0rc2`.

## Backward Compatibility

- Likelihood constructors without `gp_link` keep their current link and stream format.
- A non-default link is recorded in the stream under a versioned `linkType` field.

## Testing Strategy

- C++ finite-difference checks on all link derivatives (1st to 3rd) and on the three new `CNoise` families.
- Python parity suite comparing `logpdf` and the Laplace marginal likelihood and gradients against GPy `v1.16.0rc2` within `ndlutil::MATCHTOL`.

## Related Requirements

- [REQ-001B](../requirements/req001B_gpy-aligned-likelihood-zoo.md)
- [REQ-0019](../requirements/req0019_nonconjugate-inference-ep-laplace.md)
- [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md)

## Implementation Status

- [x] Phase 1: `CLinkFunction` and `gpc.likelihoods.link_functions`
- [x] Phase 2: `LogGaussian`, `Weibull`, `LogLogistic` in C++ and Python
- [x] Phase 3: GPy `v1.16.0rc2` parity tests and stream round-trips

## References

- GPy `v1.16.0rc2`: `GPy/likelihoods/__init__.py`, `GPy/likelihoods/link_functions.py`, `GPy/likelihoods/loggaussian.py`, `GPy/likelihoods/weibull.py`, `GPy/likelihoods/loglogistic.py`
- [CIP-003A](./cip003A.md) — GPy-aligned likelihood zoo
- [CIP-0031](./cip0031.md) — Non-conjugate inference (EP / Laplace)

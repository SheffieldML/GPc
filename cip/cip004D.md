---
author: "Neil Lawrence"
created: "2026-11-30"
id: "004D"
last_updated: "2026-12-01"
status: "Closed"
compressed: false
related_requirements: ["001C", "0008", "000E"]
related_cips: ["003B", "0014", "001D"]
tags:
- cip
- priors
- transforms
- constraints
- gpy
- parity
title: "Expanded priors (gpc.priors) and bounded parameter constraints"
---

# CIP-004D: Expanded priors (`gpc.priors`) and bounded parameter constraints

> CIPs describe HOW to achieve requirements (WHAT). This CIP extends [REQ-001C](../requirements/req001C_posterior-samples-of-gp-hyperparameters.md), [REQ-0008](../requirements/req0008_gpy-like-parameter-access.md), and [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md) to match GPy's `GPy.priors` catalogue and `paramz` bounded parameter constraints.

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work (2026-12-01)
- [x] In Progress - Actively being implemented (2026-12-01)
- [x] Implemented - Work complete, awaiting verification (2026-12-01)
- [x] Closed - Verified and complete (2026-12-01, PR #181 merged)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

Today GPc supports two prior families (`gamma` and zero-mean `gaussian`) via `gpc.inference.set_prior`, and `CTransform` supports unconstrained, positive (`exp` / `neglogexp`), and `[0, 1]` sigmoid transforms. GPy users routinely attach `Gaussian(mu, sigma)`, `LogGaussian(mu, sigma)`, `Gamma(a, b)`, `InverseGamma(a, b)`, `Uniform(lower, upper)`, `HalfT(A, nu)`, `Exponential(l)`, `StudentT(mu, sigma, nu)` or `MultivariateGaussian(mu, var)` priors, and constrain parameters to arbitrary intervals via `constrain_bounded(lower, upper)`. Checked against `GPy/core/parameterization/priors.py` in `v1.16.0rc2`. Note the name `HalfT`, not `HalfStudentT`, which the first draft used. `constrain_bounded` comes from paramz (`paramz/core/constrainable.py`), where it uses the `Logistic(lower, upper)` transformation (`paramz/transformations.py`). That is the reference for `CBoundedTransform`.

This CIP adds:
1. A general bounded logistic/logit transform `CBoundedTransform(lower, upper)` in `CTransform` and `model.constrain_bounded(path, lower, upper)` in the Python façade.
2. The remaining GPy `v1.16.0rc2` scalar and vector prior families in C++ (`CDist` / `CHmc` / `COptimisable`) and a `gpc.priors` module matching `GPy.priors`.

## Motivation

- **Interoperate With the GP Ecosystem**: Bayesian hyperparameter inference and MAP estimation in GPy rely on `GPy.priors.*` and `constrain_bounded`; supporting the same families removes manual reparameterisation when porting models.
- **Compose Through Interfaces**: New priors implement `CDist` and new bounds implement `CTransform`, so MAP optimisation (`COptimisable`), HMC (`CHmc`), and stream serialisation (`CStreamInterface`) pick them up automatically.
- **Assert Invariants and Verify Against Reference**: Every transform and prior ships with `checkGradients` verification and log-density/gradient comparisons against GPy `v1.16.0rc2`.

## Detailed Description

### 1. Bounded Parameter Constraints (`CTransform`)

- Add `CBoundedTransform(double lower, double upper)` to `CTransform.h` / `CTransform.cpp` mapping \(\mathbb{R} \to (\text{lower}, \text{upper})\) via scaled sigmoid \(x = l + (u - l)\sigma(z)\), with exact inverse, derivative, and log-Jacobian for HMC.
- Validate `lower < upper` via `BOUNDCHECK` / `SANITYCHECK`.
- Expose `model.constrain_bounded(path, lower, upper)` (and `constrain_positive`, `unconstrain`) on `gpc.models.*`.
- Support `.model` stream round-trip for bounded transforms.

### 2. Expanded Prior Families (`gpc.priors`)

Add C++ `CDist` subclasses (with `logProb`, `getGradInput`, and stream I/O) and thin Python descriptors in `gpc.priors`:

| GPy class (`GPy.priors`) | GPc C++ class | Parameters |
|--------------------------|---------------|------------|
| `Gaussian` (general mean) | `CGaussianDist` (extend with `mean`, `variance`) | `mu`, `sigma2` |
| `Gamma` | `CGammaDist` (existing) | `a`, `b` |
| `LogGaussian` | `CLogGaussianDist` | `mu`, `sigma` |
| `HalfT` | `CHalfTDist` | `A`, `nu` |
| `InverseGamma` | `CInverseGammaDist` | `a`, `b` |
| `Uniform` | `CUniformDist` | `lower`, `upper` |
| `Exponential` | `CExponentialDist` | `l` |
| `StudentT` | `CStudentTDist` | `mu`, `sigma`, `nu` |
| `MultivariateGaussian` | `CMvGaussianDist` | `mu`, `var` |

Support attaching priors both via `gpc.inference.set_prior(model, path, prior)` and via `model.set_prior(path, gpc.priors.LogGaussian(0, 1))`.

## Implementation Plan

1. **Phase 1 — `CBoundedTransform`**: Implement in `CTransform.h`/`CTransform.cpp`, add gradient and Jacobian tests, wire into `.model` stream I/O and Python `constrain_bounded`.
2. **Phase 2 — C++ prior distributions**: Implement `LogGaussian`, `HalfT`, `InverseGamma`, `Exponential`, `StudentT`, `Uniform`, general-mean `Gaussian`, and `MultivariateGaussian` in `CDist`, wire into `COptimisable` and `CHmc`.
3. **Phase 3 — `gpc.priors` façade & GPy parity tests**: Expose `gpc.priors` module and verify `lnpdf`, `lnpdf_grad`, MAP objectives, and HMC targets against GPy `v1.16.0rc2`.

## Backward Compatibility

- Purely additive; existing `gamma:a,b` and `gaussian:prec` string specs and existing `.model` files remain supported unchanged.

## Testing Strategy

- C++ `checkGradients` on `CBoundedTransform` (including HMC log-Jacobian) and every new `CDist`.
- Python parity tests comparing `lnpdf`, `lnpdf_grad`, and bounded MAP optimisation against GPy `v1.16.0rc2` within `ndlutil::MATCHTOL`.
- Stream round-trip tests for bounded transforms and attached priors.

## Related Requirements

- [REQ-001C](../requirements/req001C_posterior-samples-of-gp-hyperparameters.md)
- [REQ-0008](../requirements/req0008_gpy-like-parameter-access.md)
- [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md)

## Implementation Status

- [x] Phase 1: `CBoundedTransform` in C++ and `constrain_bounded` in Python
- [x] Phase 2: Expanded `CDist` prior families in C++ (`COptimisable` + `CHmc`)
- [x] Phase 3: `gpc.priors` façade and GPy parity tests

## References

- GPy `v1.16.0rc2`: `GPy/core/parameterization/priors.py` (classes `Gaussian`, `Uniform`, `LogGaussian`, `MultivariateGaussian`, `Gamma`, `InverseGamma`, `HalfT`, `Exponential`, `StudentT`)
- paramz `0.10.0`: `paramz/transformations.py` (`Logistic(lower, upper)`), `paramz/core/constrainable.py` (`constrain_bounded`)
- [CIP-003B](./cip003B.md) — HMC posterior sampling
- [CIP-0014](./cip0014.md) — GPy-like parameter paths

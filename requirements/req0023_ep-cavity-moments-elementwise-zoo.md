---
id: "0023"
title: "EP cavity moments exist for the CapPointDerivs elementwise likelihood zoo"
status: "Validated"
priority: "Medium"
created: "2026-12-07"
last_updated: "2026-12-07"
related_tenets: ["ecosystem-interoperability", "compose-through-interfaces", "assert-and-verify"]
stakeholders: ["modellers", "maintainers", "gpy-porters"]
tags: ["ep", "cavity-moments", "poisson", "student-t", "likelihoods"]
---

# REQ-0023: EP cavity moments exist for the CapPointDerivs elementwise likelihood zoo

## Description

Expectation Propagation on dense FTC `CGp` supports the same **elementwise** non-Gaussian likelihoods that already expose Laplace / ESS per-point derivatives (notably Student-t and Poisson in the first delivery), by advertising verified `CapCavityMoments` (exact or high-quality quadrature / analytic moments as documented per family).

Today EP on `CGp` requires cavity moments; ESS and Laplace require point derivatives. Among common non-Gaussian families only probit sits in both sets, so ESS vs EP comparisons cannot reach Poisson or Student-t. This requirement closes that gap without inventing a second EP stack.

**Why this matters.** Ecosystem interoperability with GPy-style non-conjugate modelling; assert-and-verify so [REQ-0022](./req0022_ess-vs-approx-verification.md) can include EP columns for the zoo; compose through the existing `ndlnoise` / `CEpInference` interfaces.

**Who benefits.** Modellers using EP for count / heavy-tailed noise; maintainers extending the ESS vs approx study; GPy porters.

## Acceptance Criteria

- [x] Student-t and Poisson advertise `CapCavityMoments` with documented moment oracles (analytic or quadrature) verified against FD / high-precision references
- [x] `CGp::setEpInference(true)` accepts those families on dense FTC; EP train / latent predictive smoke passes
- [x] At least one ESS-or-Laplace cross-check exists per new family (or the CIP-0058 harness gains EP columns once moments ship)
- [x] Families that remain without cavity moments (e.g. ordered / ncnm if still unsupported for ESS) stay explicitly refused
- [x] Non-goals: multi-class block EP redesign; power-EP / damping knobs on `CGp` (separate backlog); replacing Laplace or ESS defaults

## Notes (Optional)

HOW is [CIP-0059](../cip/cip0059.md). Extends [REQ-0019](./req0019_nonconjugate-inference-ep-laplace.md). Enables fuller [REQ-0022](./req0022_ess-vs-approx-verification.md) coverage.

## References

- **Related Tenets**: ecosystem-interoperability, compose-through-interfaces, assert-and-verify
- **External Links**: Zoeter / Minka EP for counts; GPy likelihoods with EP moments

## Progress Updates

### 2026-12-07
CIP-0059 Closed. Status → Validated.

### 2026-12-07
CIP-0059 Accepted. Status → In Progress.

### 2026-12-07
Drafted from CIP-0053 close-out review: EP ∩ ESS is probit-only today.

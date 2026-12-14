---
id: "0022"
title: "Users can verify Laplace and EP latent approximations against ESS across supported likelihoods"
status: "Validated"
priority: "Medium"
created: "2026-12-07"
last_updated: "2026-12-14"
related_tenets: ["assert-and-verify", "compose-through-interfaces", "ecosystem-interoperability"]
stakeholders: ["modellers", "teachers", "maintainers"]
tags: ["mcmc", "ess", "laplace", "ep", "verification", "likelihoods"]
---

# REQ-0022: Users can verify Laplace and EP latent approximations against ESS across supported likelihoods

## Description

A maintainer or teacher can compare fixed-\(\theta\) elliptical slice sampling of latents ([REQ-0020](./req0020_posterior-samples-of-latent-functions.md)) to Laplace and, where cavity moments exist, EP approximations, **across** the elementwise likelihoods that advertise per-point derivatives — not only on one hard-coded probit design.

The comparison reports gaps in latent means, latent variances (or diagonal predictive variance), and predictive output summaries, with Monte Carlo / ESS-scaled bands documented. Multiple hyperparameter settings are exercisable so the gate is a small study, not a single pass/fail fixture.

**Why this matters.** Assert Invariants and Verify Against Reference: CIP-0053 closed with a single probit §7 harness; that proves the wires, not the approximation quality across the CIP-003A zoo. Compose Through Interfaces: reuse `CEss`, `laplaceLatentMeanVar`, and `epLatentMeanVar` without a second sampler. Ecosystem: teachers need the same story GPy users expect when contrasting EP / Laplace to MCMC.

**Who benefits.** Maintainers validating Laplace/EP after likelihood changes; teachers demonstrating approximation error; modellers choosing inference for Poisson / Student-t / etc.

## Acceptance Criteria

- [x] A runnable harness loops over CapPointDerivs elementwise likelihoods supported by ESS and Laplace
- [x] For each design, ESS latent (and predictive) summaries are compared to Laplace within documented Monte Carlo + discrepancy bands
- [x] Where EP runs (CapCavityMoments overlap), the same harness compares EP; likelihoods without cavity moments skip EP with an explicit note
- [x] At least two distinct \(\theta\) settings (or designs) are exercised
- [x] Reports cover mean, variance (or equivalent), and predictive output — not means alone
- [x] Non-goals: replacing CIP-0053’s existing single-design gate; joint \(p(\mathbf f,\theta\mid\mathbf y)\) ([REQ-0021](./req0021_joint-whitened-posterior-samples.md)); multi-class block ESS; shipping a GUI benchmark suite

## Notes (Optional)

HOW is [CIP-0058](../cip/cip0058.md). Builds on [REQ-0020](./req0020_posterior-samples-of-latent-functions.md) / [CIP-0053](../cip/cip0053.md) and [REQ-0019](./req0019_nonconjugate-inference-ep-laplace.md). EP coverage for Student-t / Poisson waits on [REQ-0023](./req0023_ep-cavity-moments-elementwise-zoo.md) / [CIP-0059](../cip/cip0059.md).

## References

- **Related Tenets**: assert-and-verify, compose-through-interfaces, ecosystem-interoperability
- **External Links**: Rasmussen & Williams; GPy classification / non-conjugate docs

## Progress Updates

### 2026-12-14
[CIP-0062](../cip/cip0062.md) Closed: easy-row harness gains an independent control-variable MCMC column (CV vs Laplace/EP and CV vs ESS).

### 2026-12-07
CIP-0058 Closed. Status → Validated (`testEss` §7 table-driven harness).

### 2026-12-07
CIP-0058 Accepted. Status → In Progress.

### 2026-12-07
Drafted from post-CIP-0053 review: §7 of `testEss` is one probit design; ESS vs Laplace works for CapPointDerivs families but is not harnessed.

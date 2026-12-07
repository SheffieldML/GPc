---
id: "0021"
title: "Users can obtain verified joint posterior samples of whitened latents and GP hyperparameters"
status: "Validated"
priority: "Medium"
created: "2026-12-07"
last_updated: "2026-12-07"
related_tenets: ["assert-and-verify", "compose-through-interfaces", "flexibility-with-performance", "ecosystem-interoperability", "lapack-owns-linear-algebra"]
stakeholders: ["modellers", "teachers", "GPy users", "maintainers"]
tags: ["mcmc", "hmc", "whitening", "joint-posterior", "latent-functions", "hyperparameters"]
---

# REQ-0021: Users can obtain verified joint posterior samples of whitened latents and GP hyperparameters

## Description

A modeller can draw samples from the **joint** posterior \(p(\mathbf f,\theta\mid\mathbf y)\) for a dense GP with a non-Gaussian observation likelihood, from both the C++ library and the `gpc` Python façade, using a **prior-whitened** reparameterisation rather than naive Gibbs on \((\mathbf f,\theta)\).

Hyperparameter-only HMC ([REQ-001C](./req001C_posterior-samples-of-gp-hyperparameters.md)) and fixed-\(\theta\) elliptical slice sampling of latents ([REQ-0020](./req0020_posterior-samples-of-latent-functions.md)) already cover the two conditional / marginal gold standards. This requirement covers the remaining Stan-style joint question: free state \((\boldsymbol\eta,\theta)\) with \(\mathbf f=\boldsymbol\mu(\mathbf X)+\mathbf U_\theta^\top\boldsymbol\eta\) (GPc Cholesky convention \(\mathbf K=\mathbf U^\top\mathbf U\)), so that moving \(\theta\) at fixed \(\boldsymbol\eta\) automatically moves \(\mathbf f\).

Sampling must be safe by construction. The kernel Gram (not the noise-augmented matrix) defines \(\mathbf U_\theta\). Unsupported shapes (sparse / SVGP / DeepGP, multi-class until a later phase, improper hyper targets without override) fail loudly. Naive ESS + HMC on \(\theta\mid\mathbf f\) is not an acceptable implementation of this requirement.

**Why this matters.** Assert Invariants and Verify Against Reference: joint MCMC answers a different scientific question from fixed-\(\theta\) ESS; shipping a slow Gibbs product would mislead users about mixing. Compose Through Interfaces: reuse `CHmc`, likelihood site gradients, and existing Cholesky adjoints rather than a second leapfrog stack. Flexibility Without a Performance Tax: whitening is one Cholesky and adjoint per \(\theta\) change, not NUTS machinery for the first delivery. LAPACK Owns the Linear Algebra: factors and adjoints stay on the `jitChol` / `CCholAdjoint` path. Interoperate With the GP Ecosystem: CSV dumps and a thin `gpc.inference` entry match the HMC / ESS façades; Stan Users Guide documents the same whitened recipe.

**Who benefits.** Modellers who need joint uncertainty over lengthscales and latents under probit / Poisson / Student-t; teachers contrasting conditional ESS with joint HMC; maintainers validating INLA / Laplace predictive uncertainty against a joint MCMC reference.

## Acceptance Criteria

- [x] For dense FTC models with supported elementwise likelihoods, users can draw joint samples of whitened latents \(\boldsymbol\eta\) (and recovered \(\mathbf f\)) together with hyperparameters \(\theta\)
- [x] The free state is whitened: \(\mathbf f=\boldsymbol\mu+\mathbf U_\theta^\top\boldsymbol\eta\) with \(\boldsymbol\eta\sim\mathcal N(\mathbf 0,\mathbf I)\) a priori; noise-augmented Grams are refused
- [x] The implementation reuses the existing HMC leapfrog surface (`CHmc` / `COptimisable`) rather than inventing a parallel sampler; first delivery may use fixed path length (NUTS adaptation is an optional later phase)
- [x] Gradients of the joint target w.r.t. \(\boldsymbol\eta\) and \(\theta\) are verified (finite difference / analytic) on at least one small model; Cholesky sensitivity uses the existing adjoint path where applicable
- [x] Sample output is verified against at least one reference: analytic or grid joint in low dimension, and/or agreement of conditional \(\mathbf f\mid\theta\) slices with ESS ([REQ-0020](./req0020_posterior-samples-of-latent-functions.md)) at fixed \(\theta\) draws
- [x] C++ and `gpc.inference` surfaces exist; samples can be written as dense CSV with named columns (latents and hypers)
- [x] Non-goals for the first delivery are explicit: naive Gibbs (ESS + \(\theta\mid\mathbf f\)); Murray–Adams surrogate-data slice as the primary product path; sparse / FITC / DTC / PITC / DTCVAR; SVGP and DeepGP; replacing EP, Laplace, ESS, or hyper-only HMC as defaults; full NUTS (optional later phase); multi-class block likelihoods (optional later phase)

## Notes (Optional)

HOW is [CIP-0057](../cip/cip0057.md). Complements [REQ-0020](./req0020_posterior-samples-of-latent-functions.md) (fixed-\(\theta\) ESS) and [REQ-001C](./req001C_posterior-samples-of-gp-hyperparameters.md) (hyper-only HMC). Builds on [REQ-0014](./req0014_observation-noise-in-likelihood.md) / [REQ-001B](./req001B_gpy-aligned-likelihood-zoo.md) likelihood oracles and [REQ-0019](./req0019_nonconjugate-inference-ep-laplace.md) non-conjugate inference.

## References

- **Related Tenets**: assert-and-verify, compose-through-interfaces, flexibility-with-performance, ecosystem-interoperability, lapack-owns-linear-algebra
- **External Links**: Murray and Adams (2010), NIPS (whitening / surrogate data); Stan Users Guide, Gaussian Processes (whitened joint HMC); Neal (2011); Hoffman and Gelman (2014) for optional NUTS phase

## Progress Updates

### 2026-12-07 (Validated)
CIP-0057 Closed. C++ target + gates, Python `whitened_joint_hmc`, docs/tutorial. NUTS / multi-class deferred.

### 2026-12-07 (In Progress)
CIP-0057 Accepted. Backlog spawned for whitened target, HMC/test gates, Python/docs, optional NUTS.

### 2026-12-07
Drafted with CIP-0057 as the follow-on from CIP-0053’s deferred joint path.

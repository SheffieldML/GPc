---
id: "0020"
title: "Users can obtain verified posterior samples of latent function values under a GP prior"
status: "Validated"
priority: "Medium"
created: "2026-12-04"
last_updated: "2026-12-14"
related_tenets: ["assert-and-verify", "compose-through-interfaces", "flexibility-with-performance", "ecosystem-interoperability", "lapack-owns-linear-algebra"]
stakeholders: ["modellers", "teachers", "GPy users", "maintainers"]
tags: ["mcmc", "elliptical-slice", "latent-functions", "non-gaussian", "sampling"]
---

# REQ-0020: Users can obtain verified posterior samples of latent function values under a GP prior

## Description

A modeller can draw samples from the posterior over the latent function values \(\mathbf f\) at the training inputs for a dense GP with a fixed Gaussian prior \(\mathbf f\sim\mathcal N(\boldsymbol\mu(\mathbf X),\mathbf K)\) and a non-Gaussian observation likelihood \(L(\mathbf y\mid\mathbf f)\), from both the C++ library and the `gpc` Python façade. Hyperparameters stay fixed for the first delivery; the sampler reuses the existing kernel Gram / Cholesky path and the likelihood `log_density` oracles rather than inventing a second likelihood surface.

Sampling must be safe by construction. The prior covariance is the kernel Gram (plus optional mean), not the noise-augmented matrix used for Gaussian marginal likelihood. Unsupported model shapes (sparse approximations, SVGP, mini-batch ELBOs, joint hyperparameter sampling) fail loudly.

A primary use of these samples is **verification**: at a fixed \(\theta\), compare ESS-based latent / predictive summaries to Laplace, EP, and related approximations so approximation error in \(\mathbf f\) can be measured without confounding joint \(p(\mathbf f,\theta\mid\mathbf y)\) MCMC. Joint whitened HMC/NUTS (Stan-style) and Murray–Adams surrogate hyper updates are non-goals of this requirement; they live in [REQ-0021](./req0021_joint-whitened-posterior-samples.md) / [CIP-0057](../cip/cip0057.md).

**Why this matters.** Compose Through Interfaces: Laplace and EP already approximate \(p(\mathbf f\mid\mathbf y,\theta)\); exact MCMC on \(\mathbf f\) at fixed \(\theta\) is the complementary verification route, and it should consume the same likelihood oracles. Assert Invariants and Verify Against Reference: silent use of the wrong Gram (noise on the diagonal) or a mean-function mismatch corrupts the chain, so both are checked against analytic, grid, and approximation-comparison references. Flexibility Without a Performance Tax: each ESS step costs one prior draw and likelihood evaluations; no NUTS or joint leapfrog machinery is required for the first gold standard. LAPACK Owns the Linear Algebra: prior draws use the existing Cholesky factor. Interoperate With the GP Ecosystem: CSV sample dumps and a thin `gpc.inference` entry match the hyperparameter-HMC pattern ([REQ-001C](./req001C_posterior-samples-of-gp-hyperparameters.md)).

**Who benefits.** Maintainers validating Laplace/EP/INLA; modellers who need correlated draws of \(\mathbf f\) under probit, Poisson, Student-t and similar likelihoods; teachers contrasting approximations with MCMC.

## Acceptance Criteria

- [x] For dense FTC models with fixed hyperparameters, users can draw posterior samples of training latents \(\mathbf f\) under supported elementwise non-Gaussian likelihoods
- [x] The prior used by the sampler is the kernel Gram (with mean function handled explicitly); noise-augmented Grams are refused or corrected with an assert
- [x] Sample output is verified against at least one analytic Gaussian case and one non-Gaussian 1-D grid / fine reference within Monte Carlo tolerances scaled by effective sample size
- [x] At fixed \(\theta\), ESS-based summaries can be compared to Laplace (and EP where applicable) on at least one small non-Gaussian example as a documented verification path
- [x] C++ and `gpc.inference` surfaces exist; samples can be written as dense CSV with named columns
- [x] Non-goals for the first delivery are explicit: joint sampling of hyperparameters and latents (including naive \(\theta\mid\mathbf f\) Gibbs and whitened joint NUTS); sparse / FITC / DTC / PITC / DTCVAR; SVGP and DeepGP; replacing EP or Laplace as the default non-conjugate path; multi-class block likelihoods (optional later phase)

## Notes (Optional)

HOW is [CIP-0053](../cip/cip0053.md) (**Closed**, ESS) and [CIP-0062](../cip/cip0062.md) (**Closed**, control-variable MH, \(D=1\)). Complements [REQ-001C](./req001C_posterior-samples-of-gp-hyperparameters.md) (hyperparameters via HMC) and [REQ-0019](./req0019_nonconjugate-inference-ep-laplace.md) (EP/Laplace approximations). Builds on the likelihood surface in [REQ-0014](./req0014_observation-noise-in-likelihood.md) / [REQ-001B](./req001B_gpy-aligned-likelihood-zoo.md). Joint follow-on: [REQ-0021](./req0021_joint-whitened-posterior-samples.md).

## References

- **Related Tenets**: assert-and-verify, compose-through-interfaces, flexibility-with-performance, ecosystem-interoperability, lapack-owns-linear-algebra
- **External Links**: Murray, Adams and MacKay (2010), "Elliptical slice sampling", AISTATS; Murray and Adams (2010), NIPS (hyperparameter / whitening / surrogate data); Stan Users Guide Gaussian Processes (whitened joint NUTS, not ESS)

## Progress Updates

### 2026-12-14
[CIP-0062](../cip/cip0062.md) Closed: second fixed-\(\theta\) sampler (`CControlVar` / `gpc.inference.control_variables`, \(D=1\)) with CIP-0058 harness column. Multi-output Phase 5 deferred.

### 2026-12-07 (Validated)
CIP-0053 Closed for elementwise first delivery (`CEss` / `testEss`, `gpc.inference.elliptical_slice`, `gp ess`). Multi-class deferred to [CIP-005A](../cip/cip005A.md). Joint whitened HMC: [REQ-0021](./req0021_joint-whitened-posterior-samples.md) / [CIP-0057](../cip/cip0057.md). ESS vs approx study: [REQ-0022](./req0022_ess-vs-approx-verification.md) / [CIP-0058](../cip/cip0058.md).

### 2026-12-07
CIP-0053 Accepted → In Progress. Requirement Ready → In Progress with backlog spawned (core `CEss`, likelihood adapter, `CGp` helper, Laplace/EP harness, Python façade, docs).

### 2026-12-04
Drafted with CIP-0053 (Proposed). Scope locked to dense FTC, fixed hypers, elementwise likelihoods for the first delivery. CIP updated with Murray / Stan / ESS-vs-NUTS analysis: ESS is the first gold standard for latent approximation comparison; joint whitened HMC/NUTS deferred.

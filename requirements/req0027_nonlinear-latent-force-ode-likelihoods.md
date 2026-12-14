---
id: "0027"
title: "Users can infer a latent driving force and kinetic parameters for outputs that respond nonlinearly through an ODE"
status: "Ready"
priority: "Medium"
created: "2026-12-14"
last_updated: "2026-12-14"
related_tenets: ["assert-and-verify", "compose-through-interfaces", "flexibility-with-performance", "ecosystem-interoperability", "lapack-owns-linear-algebra"]
stakeholders: ["modellers", "teachers", "maintainers", "GPmat users"]
tags: ["latent-force", "ode", "nonlinear", "mcmc", "control-variables", "gene-regulation", "transcription"]
---

# REQ-0027: Users can infer a latent driving force and kinetic parameters for outputs that respond nonlinearly through an ODE

## Description

A modeller can fit outputs that are a **deterministic, nonlinear ODE functional** of a shared Gaussian-process latent force, and obtain posterior samples of the force and of the kinetic parameters, from both the C++ library and the `gpc` Python façade.

The first delivery covers the transcriptional-regulation family of Titsias, Lawrence and Rattray (NIPS 2008): each gene \(j\) obeys

\[
\frac{dx_j(t)}{dt}=B_j+S_j\,g_j\big(a(t)\big)-D_j\,x_j(t),\qquad a(t)=\exp f(t),\quad f\sim\mathcal{GP},
\]

with \(g_j\) linear, Michaelis–Menten activation, or repression, observations at a few time points, and Gaussian (or other CapPointDerivs) noise on \(x_j\). The latent \(f\) lives on a dense uniform time grid and is sampled with the control-variable method ([REQ-0020](./req0020_posterior-samples-of-latent-functions.md) / [CIP-0062](../cip/cip0062.md)). Kinetic parameters \(\boldsymbol\psi\) are updated in an alternating Metropolis-within-Gibbs scheme at **fixed** kernel hyperparameters.

This requirement **lifts** the “non-Gaussian or nonlinear dynamical systems” non-goal of [REQ-001F](./req001F_latent-force-kernels.md). Linear SIM/LFM kernels remain the exact closed-form path; this requirement covers the case where no kernel exists because the response saturates or the driving signal is a nonlinear link of \(f\).

**Why this matters.** Compose Through Interfaces: the ODE is a deterministic map in front of an unchanged observation noise, and the sampler consumes only \(\log p(\mathbf Y\mid\mathbf f)\) through the `CLatentLogLik` seam. Assert Invariants and Verify Against Reference: the linear identity-link limit must recover the SIM-kernel Gaussian posterior; two independent samplers (control variables and ESS) must agree on the nonlinear case. Flexibility Without a Performance Tax: the stable Simpson recursion is \(O(P)\) per gene per evaluation, with no new dense linear algebra beyond the existing GP prior factor. LAPACK Owns the Linear Algebra: prior draws and control-variable conditionals reuse the CIP-0062 path. Interoperate With the GP Ecosystem: kinetic parameters use GPy-style paths and the same transforms/priors as other optimisable models.

**Who benefits.** Modellers of gene regulation and other saturating latent-force systems; teachers reproducing the NIPS 2008 p53 analysis; maintainers who need a verified nonlinear ODE likelihood against which variational approximations can be judged.

## Acceptance Criteria

- [ ] Users can construct a transcriptional-regulation model on a uniform time grid with per-gene response type (`linear` / `activation` / `repression`), link (`exp` default; `identity` for the SIM reference), observation indices on even grid nodes, and kinetic parameters with positive transforms and priors
- [ ] The ODE solution and \(\partial\mathbf x/\partial\boldsymbol\psi\) are verified (quadrature order, finite-difference gradients), including regimes where the unrecursed \(e^{D_j u}\) form overflows in double precision
- [ ] With `identity` link, `linear` response, \(B_j=A_j=0\) and Gaussian noise, control-variable and ESS sample moments of \(\mathbf f\) match the exact SIM-kernel Gaussian posterior within Monte Carlo bands plus a documented quadrature slack
- [ ] For nonlinear responses at fixed \(\boldsymbol\psi\), control-variable and ESS posteriors of \(\mathbf f\) agree within combined Monte Carlo bands
- [ ] An alternating sampler updates \(\mathbf f\mid\mathbf Y,\boldsymbol\psi\) (control variables) and \(\boldsymbol\psi\mid\mathbf f,\mathbf Y\) (random-walk Metropolis at least; HMC optional in the same delivery); synthetic recovery achieves nominal credible-interval coverage within a binomial band
- [ ] Unpinned models without priors on the symmetric (identifiable) directions refuse construction with a message that names the free directions
- [ ] C++ and `gpc` surfaces exist for the model and for sampling; kinetic parameters are reachable by structural paths
- [ ] Non-goals for the first delivery are explicit: sampling kernel hyperparameters \(\theta\); multiple latent forces \(Q>1\); transcriptional delays; stiff / adaptive / implicit ODE solvers; observation times off the grid; sparse or variational substitutes for the MCMC reference; committing third-party time-course data without confirmed redistribution rights (synthetic fixtures and run-time fetch are allowed)

## Notes (Optional)

HOW is [CIP-0063](../cip/cip0063.md). Builds on [REQ-001F](./req001F_latent-force-kernels.md) (SIM as exact linear reference), [REQ-0020](./req0020_posterior-samples-of-latent-functions.md) (control-variable and ESS samplers), and the likelihood zoo in [REQ-001B](./req001B_gpy-aligned-likelihood-zoo.md). Joint \(\theta\) with the ODE is a follow-on in the spirit of [REQ-0021](./req0021_joint-whitened-posterior-samples.md), not this requirement.

## References

- **Related Tenets**: assert-and-verify, compose-through-interfaces, flexibility-with-performance, ecosystem-interoperability, lapack-owns-linear-algebra
- **External Links**: Titsias, Lawrence and Rattray (2008), NIPS 21; Barenco et al. (2006), Genome Biology; Rogers, Khanin and Girolami (2007), BMC Bioinformatics; Lawrence, Sanguinetti and Rattray (2007), NIPS 19 (SIM)
- Related requirements: [REQ-001F](./req001F_latent-force-kernels.md), [REQ-0020](./req0020_posterior-samples-of-latent-functions.md), [REQ-001B](./req001B_gpy-aligned-likelihood-zoo.md)

## Progress Updates

### 2026-12-14

Drafted Ready with [CIP-0063](../cip/cip0063.md) Accept. CIP-0062 Closed, so the `CLatentLogLik` / control-variable seam is available. Lifts the nonlinear dynamical-systems non-goal recorded on REQ-001F.

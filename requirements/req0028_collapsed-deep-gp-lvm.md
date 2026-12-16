---
id: "0028"
title: "Users can train a collapsed deep GP-LVM hierarchy (Damianou & Lawrence 2013 subset)"
status: "Implemented"
priority: "Medium"
created: "2026-12-15"
last_updated: "2026-12-15"
related_tenets: ["compose-through-interfaces", "assert-and-verify", "ecosystem-interoperability", "lapack-owns-linear-algebra"]
stakeholders: ["maintainers", "modellers", "teachers"]
tags: ["deep-gp", "gplvm", "mrd", "collapsed", "aistats-2013", "hierarchical"]
---

# REQ-0028: Users can train a collapsed deep GP-LVM hierarchy (Damianou & Lawrence 2013 subset)

## Description

GPc provides a **collapsed** variational deep GP-LVM: a stack of Bayesian GP-LVM layers in which the bottom layer may be multi-view (MRD), higher layers map latent → latent, and the objective is a sum of per-layer VarDTC bounds with one KL per latent layer. The first delivery matches the Damianou & Lawrence (AISTATS 2013) unsupervised toy hierarchy (§4.1 / fig. 2) as a **library capability**: two observation views, latent widths \(Q=\{6,4\}\), RBF (+ bias) with ARD, PCA initialisation, latent means and ARD scales readable after training, and `checkGradients` on a tiny hierarchy.

This is **not** the supervised doubly stochastic deep GP of [REQ-001A](./req001A_deep-gaussian-processes.md) / [CIP-0035](../cip/cip0035.md). That requirement listed deep GP-LVM as a non-goal; this requirement owns the collapsed hierarchical latent model.

**Why this matters.** The 2013 unsupervised claim needs a joint hierarchy that single-layer MRD and supervised `DeepGP` cannot express. Compose Through Interfaces — reuse `CBayesGplvm` / `CMrd` psi paths. Assert and Verify — gradient checks and a small recovery smoke on the Matlab toy arrays. Interoperate With the GP Ecosystem — same model surface as SheffieldML/deepGP and PyDeepGP’s Damianou ports.

**Who benefits.** Modellers and teachers who need the collapsed hierarchy in GPc; notebook authors (SheffieldML/notebook) who will walk through fig. 2 once the façade ships.

## Acceptance Criteria

- [ ] Callers can build a hierarchy with \(L \ge 2\) latent layers: leaf layer observes \(V \ge 1\) views (MRD when \(V \ge 2\)), parent layers are Bayesian GP-LVMs whose outputs are the variational inputs of the child
- [ ] Objective is \(\sum_\ell \mathcal{L}_{\mathrm{VarDTC}}^{(\ell)} - \sum_\ell \mathrm{KL}(q_\ell\|p)\) with one KL per latent layer (no double-counting across views)
- [ ] Gradients for every layer’s \(q(\mathbf{X})\), \(Z\), kernels and noise pass `checkGradients` on a tiny two-view, two-layer problem
- [ ] Default kernels for the paper slice are RBF-ARD (+ optional bias/white) with concat-PCA / PCA init matching the Matlab demo spirit
- [ ] Python façade exposes the model with latent means, per-layer ARD scales, and ELBO / objective; staged optimisation matching the Matlab warm-start spirit is available
- [ ] A short native or façade smoke can load the Matlab toy arrays (from a local path or test fixture) and report linear \(R^2\) of true factors on recovered means (no hard match to Matlab optimiser numbers)
- [ ] Non-goals for the first delivery are explicit: SheffieldML/notebook Colab walkthroughs (owned by notebook CIP-000D); USPS five-layer model selection; high-five demos; doubly stochastic unsupervised deep GP-LVM; dynamics priors; back-constraints; non-Gaussian leaves; GPU; changes to existing `CDeepGp` / `DeepGP` defaults

## Notes (Optional)

HOW is [CIP-0065](../cip/cip0065.md). Public Jupyter / Colab recreation of fig. 2 (including download of `hgplvmSampleDataTr1.mat`) is [SheffieldML/notebook CIP-000D](https://github.com/SheffieldML/notebook/blob/main/cip/cip000D.md), blocked on this requirement’s façade.

Numbering note: [REQ-0027](./req0027_nonlinear-latent-force-ode-likelihoods.md) is already the nonlinear latent-force ODE requirement on `main`; this deep GP-LVM requirement is **0028**.

## References

- **Related Tenets**: compose-through-interfaces, assert-and-verify, ecosystem-interoperability, lapack-owns-linear-algebra
- **External Links**: Damianou & Lawrence (2013), *Deep Gaussian Processes*, AISTATS; Matlab demos in SheffieldML/deepGP (`demToyUnsupervised.m`); PyDeepGP `examples/damianou2013/`

## Progress Updates

### 2026-12-15
Requirement drafted as Proposed alongside CIP-0065. Notebook deliverable split to SheffieldML/notebook CIP-000D. Renumbered **0028** after discovering REQ-0027 was taken by CIP-0063 on `main`. Status → In Progress with CIP-0065 Accept.

---
id: "2026-11-28_cip0042-phase3-svgp-and-mappings"
title: "SVGP mean functions and remaining mappings"
status: "Completed"
priority: "Medium"
created: "2026-11-28"
last_updated: "2026-11-28"
category: "features"
related_cips: ["0042"]
owner: "Neil Lawrence"
dependencies: ["2026-11-28_cip0042-phase1-cmean-dense-ftc"]
tags:
- backlog
- mean-function
- gpy
---

# Task: SVGP mean functions and remaining mappings

> Implements a phase of [CIP-0042](../../cip/cip0042.md).

## Description

`CSvgp` mean at the data (or minibatch) and at Z, with gradients to the mean parameters and to Z via `gradX`. Add `CCompoundMean`, `CKernelMean`, `CMlpMean`, `CPiecewiseLinearMean`.

## Acceptance Criteria

- [x] SVGP objective agrees with GPy on a fixed minibatch
- [x] `checkGradients` passes for every new mapping, including `gradX`
- [x] `CMlpMean`, `CKernelMean`, `CPiecewiseLinearMean` match GPy forward values
- [x] Minibatch step cost is unchanged in N

## Implementation Notes

Whitened parameterisation: q(u) is centred on mu(Z). GPy reference: `inference/latent_function_inference/svgp.py` (`prior_mean_u`, `prior_mean_f`, `dL_dmfX`, `dL_dmfZ`).

## Related

- CIP: 0042

## Progress Updates

### 2026-11-28

Task created from the accepted CIP-0042.

### 2026-11-28 (completion)

Phase 3a added `CCompoundMean`, `CKernelMean`, `CMlpMean` and `CPiecewiseLinearMean`, each checked against GPy forward values, parameter gradients and `gradX`, and by finite differences.

Phase 3b added a mean to `CSvgp` (`setMean`, `clearMean`, `hasMean`, `getMean`). The latent is f(x) = mu(x) + a(x)^T v with whitened q(v), so q(u) is centred on mu(Z) and the KL term is unchanged. The mean therefore shifts only the marginal means, and its gradient is c dE/dmu summed over the batch (plus `gradX` into the input gradient for deep-GP use). `getQMean()` and `setQ()` speak in u, adding and removing mu(Z), which is GPy's `q_u_mean`. Mean parameters follow beta in the optimiser vector. The CVI natural-gradient step linearises around the whitened part of the mean (marginal mean minus mu(x)).

Findings:
- GPy's SVGP gradients with a mean function agree with finite differences of its own bound (unlike `VarDTC`). The comparison holds q(u) fixed in u-space, GPy's convention, by re-imposing `setQ` after each perturbation; our analytic gradients hold the whitened q fixed and are checked separately by finite differences.
- No Z gradient arises from mu(Z) in the whitened parameterisation. GPy's `dL_dmfZ` exists because it holds the unwhitened mean fixed.
- A small minibatch (B*4 < N) with a mean never builds the full-data matrices.
- Deep-GP hidden-layer calls (`marginalsAt`, `marginalsGradAt`) refuse a mean until Phase 5. A mean needs point inducing.

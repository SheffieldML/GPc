---
id: "2026-11-28_cip0042-phase4-ep-laplace"
title: "Prior mean in EP and Laplace inference"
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

# Task: Prior mean in EP and Laplace inference

> Implements a phase of [CIP-0042](../../cip/cip0042.md).

## Description

Pass mu(X) as the prior mean to the EP engine (do not shift discrete targets) and implement Laplace mode finding with f = mu + K a.

## Acceptance Criteria

- [x] EP posterior agrees with GPy EP with `mean_function` on a classification fixture
- [x] Laplace passes `checkGradients` and agrees with an independent dense Newton solve with the mean added
- [x] Zero mean reproduces current EP and Laplace results bit-for-bit

## Implementation Notes

`CGp` EP currently reads `*py` directly. GPy does not implement Laplace with a mean function; this goes beyond GPy.

## Related

- CIP: 0042

## Progress Updates

### 2026-11-28

Task created from the accepted CIP-0042.

### 2026-11-28 (completion)

EP: `CEpInference` already accepted a prior mean `m0`; `CGp::epLogLikelihood` now passes mu(X) (N x D, on f directly, no scale or bias, as EP never used scaled targets). dL/dmu is `alpha` with the sites fixed, which is GPy's `dL_dm`. Predictions add mu(X*). The GPy comparison (two classification fixtures, linear and additive means) agrees on the log marginal, latent mean and variance, and the mean-parameter gradients.

Laplace: `CLaplaceInference::run` takes `m0`; the mode is f = m0 + K a, with the Newton system, objective and log|B| acting on f - m0 (R&W 3.4 with a prior mean). dL/dK is unchanged (the implicit term uses a = K^-1(f - m0)). dL/dm0 = a + (I + K W)^-T dL/df, where d f_hat / d m0 = (I + K W)^-1 is the matrix `I_KW_i` already formed for dL/dK; `fillDLDm` returns it. GPy asserts for Laplace with a mean function, so the reference is an independent numpy Newton solve (scripts/gen_mean_fixtures.py, `_laplace_twin`); the log marginal, latent predictions and mean-parameter gradients agree, and the full gradient matches finite differences.

Findings:
- GPy's EP mean gradient is correct (unlike `VarDTC`): the reported gradients equal finite differences of its own marginal.
- A zero mean gives bit-identical log marginals, predictions and gradients for EP and Laplace.
- Setting a mean on a non-Gaussian model needs EP or Laplace on first (otherwise the mean would be ignored, so we refuse); turning EP off under such a mean is refused too.
- Block Laplace (likelihood block size > 1, for example softmax) is supported: `runBlock` takes N x b prior means, the stacked system works on g = f - m0, and dL/dm0 = a + (I + W K)^-1 s, which equals the existing `u` vector. It is verified against finite differences and zero-mean bit-identity; there is no GPy reference because GPy asserts on Laplace with a mean. Block EP is supported because the engine takes N x K prior means.

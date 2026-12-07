---
id: "2026-12-07_cip0057-whitened-target"
title: "CIP-0057: CWhitenedJointTarget + Cholesky VJP"
status: "Completed"
priority: "High"
created: "2026-12-07"
last_updated: "2026-12-07"
completed_date: "2026-12-07"
category: "features"
related_cips: ["0057"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- hmc
- whitening
- mcmc
- inference
---

# Task: `CWhitenedJointTarget` + Cholesky VJP

## Description

Implement a `COptimisable` / `CPosteriorTarget` adapter over dense FTC `CGp` with free state \((\boldsymbol\eta,\theta)\), \(\mathbf f=\boldsymbol\mu+\mathbf U^\top\boldsymbol\eta\), site log-likelihood via `essLogLikelihood`, and \(\nabla_\theta\) through `cholAdjointUpperBlocked` + kernel `getGradTransParams`.

## Acceptance Criteria

- [x] Construction refuses sparse / non-FTC / multi-output / block likelihoods with typed errors
- [x] `getOptParams` / `setOptParams` pack \(\boldsymbol\eta\) then the GP hyper block
- [x] Objective is \(-\log\pi\) (standard-normal \(\boldsymbol\eta\), site \(L\), hyper priors); Jacobian via `CPosteriorTarget`
- [x] Finite-difference gates for \(\nabla_{\boldsymbol\eta}\) and \(\nabla_\theta\) on a tiny design
- [x] Wired into makefile and CMake sources

## Related

- CIP: 0057

## Progress Updates

### 2026-12-07 (Completed)
Shipped `CWhitenedJointTarget` + `essLogLikelihoodGrad`, Cholesky VJP via `cholAdjointUpperBlocked`, `testWhitenedJoint` FD/sparse gates. makefile + CMake wired.

### 2026-12-07

Task created on Accept of CIP-0057. First delivery slice.

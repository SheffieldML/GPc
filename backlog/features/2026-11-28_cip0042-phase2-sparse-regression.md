---
id: "2026-11-28_cip0042-phase2-sparse-regression"
title: "Mean functions for sparse regression approximations"
status: "Completed"
priority: "High"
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

# Task: Mean functions for sparse regression approximations

> Implements a phase of [CIP-0042](../../cip/cip0042.md).

## Description

Support a mean function in DTCVAR, DTC, FITC and PITC. Derive the gradient of the bound with respect to the centred target for each, and enable each only once its finite-difference test passes.

## Acceptance Criteria

- [x] `checkGradients` passes for each of DTCVAR, DTC, FITC, PITC (stable and LQ modes at 1e-5; legacy mode at 1e-3 / 1e-2 because that path is ill-conditioned even without a mean)
- [x] With inducing points equal to the data, each sparse model equals FTC with the same mean
- [x] DTCVAR agrees with GPy `SparseGPRegression(mean_function=...)`
- [x] Heteroscedastic noise asserts, as GPy raises
- [x] Each unfinished configuration throws a typed error: sparse with a mean and learnt output scales (the sparse scale gradient does not exist, with or without a mean), `CSparsePpa` with a mean, EP, Laplace, GP-LVM

## Implementation Notes

Sites that read `m`: `CGp.cpp` data-fit terms around `gbetaM2L`, `Bbar`, `diagMMT`, block (PITC) paths. GPy refuses DTC/FITC/PEP, so there is no external reference for those; the FTC limit and finite differences are the gate.

## Related

- CIP: 0042

## Progress Updates

### 2026-11-28

Task created from the accepted CIP-0042.

### 2026-11-28 (completion)

Added `CGp::_meanGradientWeights`. Every approximation has the marginal N(m | 0, Q + Lambda) (the DTCVAR trace term does not involve m), so dL/dmu = (Q + Lambda)^-1 m. With Woodbury and the existing `Alpha` this is beta (m - K_fu Alpha) for DTC/DTCVAR, beta D^-1 (m - K_fu Alpha) for FITC and beta D_b^-1 (m_b - K_bu Alpha) per block for PITC. No change to the likelihood code was needed: the shift in `updateM` already reaches every approximation.

Findings:
- **GPy's `dL_dm` in `VarDTC` is wrong** (reported upstream: [SheffieldML/GPy#1343](https://github.com/SheffieldML/GPy/issues/1343); the missing factor is `precision` on the correction term). Its reported mean-parameter gradients disagree with finite differences of its own log likelihood (for example -527 against -69.4); GPc's analytic gradients match those finite differences. The fixtures therefore record the central difference of GPy's bound as the reference gradient and keep GPy's reported value in `gpy_reported_gradient`. Kernel and noise gradients from GPy are correct.
- GPy's `VarDTC` bound carries jitter errors when K_uu is ill-conditioned (cond ~ 3e5): at the optimum it differs from an exact numpy Titsias bound by 5e-3 while GPc agrees to 1e-10. The tight comparison is at the initial parameters; the optimum uses a 2e-2 tolerance.
- Heteroscedastic (non-spherical) noise is refused with a mean, as in GPy.

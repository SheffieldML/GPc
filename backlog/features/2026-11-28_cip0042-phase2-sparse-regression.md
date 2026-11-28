---
id: "2026-11-28_cip0042-phase2-sparse-regression"
title: "Mean functions for sparse regression approximations"
status: "Proposed"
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

- [ ] `checkGradients` passes for each of DTCVAR, DTC, FITC, PITC
- [ ] With inducing points equal to the data, each sparse model equals FTC with the same mean
- [ ] DTCVAR agrees with GPy `SparseGPRegression(mean_function=...)`
- [ ] Heteroscedastic noise asserts, as GPy raises
- [ ] Each unfinished approximation throws a typed error naming it

## Implementation Notes

Sites that read `m`: `CGp.cpp` data-fit terms around `gbetaM2L`, `Bbar`, `diagMMT`, block (PITC) paths. GPy refuses DTC/FITC/PEP, so there is no external reference for those; the FTC limit and finite differences are the gate.

## Related

- CIP: 0042

## Progress Updates

### 2026-11-28

Task created from the accepted CIP-0042.

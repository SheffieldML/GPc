---
id: "2026-11-28_cip0042-phase1-cmean-dense-ftc"
title: "CMean contract and dense FTC mean functions"
status: "Completed"
priority: "High"
created: "2026-11-28"
last_updated: "2026-11-28"
category: "features"
related_cips: ["0042"]
owner: "Neil Lawrence"
dependencies: ["2026-11-28_cip0042-phase0-gpy-fixtures"]
tags:
- backlog
- mean-function
- gpy
---

# Task: CMean contract and dense FTC mean functions

> Implements a phase of [CIP-0042](../../cip/cip0042.md).

## Description

Add `CMean.h/.cpp`, `CConstantMean`, `CLinearMean`, `CIdentityMean`, `CAdditiveMean`; wire into `CGp` (`setMean`, `updateM`, latent/predictive/posterior mean, parameter concatenation after existing parameters, `checkGradients`, stream, `paramPaths`).

## Acceptance Criteria

- [x] With no mean function, behaviour is unchanged: testCGp, testParamPaths, testNoisePrior, testInterchange, testEp, testOptimisable, testSvgp and testDeepGp pass; no `meanFunction` key is written
- [x] `checkGradients` passes for every parameter of every Phase 1 mapping
- [x] Dense GP regression agrees with the Phase 0 GPy fixtures within `ndlutil::MATCHTOL`
- [x] `DIMENSIONMATCH` on input/output dimension at `setMean`; typed refusal on every unsupported approximation, IVM, GPLVM and heteroscedastic path
- [x] Stream round-trip (optimiser vectors and mean `equals`; `CGp::equals` itself fails on a no-mean round trip too, predating this work); old `.model` files load unchanged
- [x] Identities: zero constant mean equals no mean; fixed constant mean equals `bias`

## Implementation Notes

Mean acts after `bias`/`scale` (D2). `dL/dmu = alpha` for the dense Gaussian case. Cache mu(X) with an up-to-date flag beside `mupToDate`. New test `testMean.cpp`; add to makefile and CMake.

## Related

- CIP: 0042

## Progress Updates

### 2026-11-28

Task created from the accepted CIP-0042.

### 2026-11-28 (completion)

Implemented `CMean.h` (header-only), `CGp` wiring and `testMean.cpp` (all pass). Findings:
- `setOptParams` rebuilt `m` in the scale block before the mean parameters were set; fixed by invalidating `m` afterwards.
- GPy's exact inference adds `1e-8` to the noise variance on the diagonal; the fixture test reproduces it (checked against an independent numpy Cholesky).
- GPy returns a single predictive-variance column for multi-output models.
- paramz omits the index of single-element parameters (`constmap.C`).
- `testGp` needs the MATLAB (matio) build and was not run.

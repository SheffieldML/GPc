---
id: "2026-12-30_ard-scales-transformed-twice"
title: "ARD input scales are given their transform twice in MRD and deep GPs"
status: "Completed"
priority: "High"
created: "2026-12-30"
last_updated: "2026-12-31"
category: "bugs"
related_cips: ["0018", "0041", "0043"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernels
- ard
- mrd
- deepgp
---

# Task: ARD input scales are given their transform twice in MRD and deep GPs

## Description

The ARD kernels (`rbfard`, `mlpard`, `reluard` and others) add a sigmoid transform for each input scale in `setInitParam()`. Their constructors call it, so calling it again adds a second one. The starting value 0.5 then maps to minus infinity, and training follows the wrong path.

Copying a kernel drops the duplicate, so most models are unaffected. These keep the kernel they are given:

- Python `MRD` and `DeepGPLVM` (`makeMrdViewKern` in `python/src/wrap_gplvm.cpp`)
- Python `DeepGP` with `rbfard`, `mlpard` or `reluard` (`python/src/wrap_deepgp.cpp`)
- `deepgp` with `reluard`

On two synthetic views (N=40, Q=3, 200 SCG iterations) `CMrd` starts at a bound of -490.1 in both cases. It reaches 5.3 with the scales set up twice and 36.9 with them set up once.

`svgp` and `CSvgp` were briefly affected on the CIP-0067 branch and are fixed there.

## Acceptance Criteria

- [x] Calling `setInitParam()` again leaves one transform per parameter, for every ARD kernel
- [x] A test covers each ARD kernel, and one trains `MRD` and `DeepGP` with ARD
- [x] Changed results are compared with GPy, and the changelog says that they change

## Related

- CIPs: 0018, 0041, 0043

## Progress Updates

### 2026-12-31

Fixed in the kernels. `linard`, `rbfard`, `mlpard`, `reluard`, `polyard`, `matern32ard`, `matern52ard` and `ratquadard` now add a transform only to a scale that has none. They also drop transforms left over when the input dimension falls. `testKern` covers all eight, and the Python tests train `MRD` and `DeepGP`.

`MRD` on two synthetic views (N=40, Q=3, M=8), from 12 starts:

- The gradient differed from finite differences by up to 41% before the fix, and by 2e-9 after it.
- GPc's bound agrees with GPy's to 3e-8 at every state, before and after training. The bound was always right; only its gradient was wrong.
- The trained bound is higher after the fix from 11 starts. Seed 2 finds a worse local optimum (10.2, was 17.7).

| Seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Before | 21.7 | 17.7 | 34.6 | 48.5 | -174.4 | 37.0 | 32.5 | 12.8 | 17.0 | 20.8 | 34.0 | 30.2 |
| After | 29.8 | 10.2 | 37.3 | 53.2 | 27.4 | 37.1 | 35.1 | 28.9 | 27.6 | 23.3 | 39.5 | 37.2 |
| GPy | 29.9 | 18.2 | 37.3 | 46.9 | 31.9 | 37.1 | 35.2 | 29.5 | 27.7 | 24.5 | 39.6 | 37.3 |

The GPy row trains two `BayesianGPLVM` views with shared latents from the same start, using L-BFGS for 400 iterations. GPc used SCG for up to 3,000. GPy has no equivalent of `DeepGP`, so that is checked against a saved and reloaded model instead, which never had the fault.

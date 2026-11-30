---
id: "2026-11-30_cip004A-phase1-wiener-static"
title: "CIP-004A Phase 1: Wrap WienerVelocity and implement Fixed, Precomputed, WhiteHeteroscedastic"
status: "In Progress"
priority: "High"
created: "2026-11-30"
last_updated: "2026-11-30"
category: "features"
related_cips: ["004A"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernels
- gpy
- cip004A
---

# Task: CIP-004A Phase 1 — `WienerVelocity`, `Fixed`, `Precomputed`, `WhiteHeteroscedastic`

## Description

Implement Phase 1 of CIP-004A:
1. Verify `CIntegratedBrownianKern` (`intbrownian`) against GPy `v1.16.0rc2` `WienerVelocity` (formula, scaling, gradients) and wrap it as `gpc.kern.WienerVelocity`.
2. Implement `CFixedKern` (`fixed`), `CPrecomputedKern` (`precomputed`), and `CWhiteHeteroscedasticKern` (`whitehetero`) in C++ (`CKern.h` / `CKern.cpp`), register them in the stream factory and CIP-0014 path naming, and wrap them in `gpc.kern`.

## Acceptance Criteria

- [x] `gpc.kern.WienerVelocity` matches GPy `v1.16.0rc2` `WienerVelocity` for `K` and `Kdiag` (same-signed, negative and mixed-sign inputs; 1e-10 relative)
- [x] `WienerVelocity` parameter gradients compared directly to GPy `v1.16.0rc2` (`test_wiener_velocity_gradients_match_gpy`: variance gradient of `sum(cov * K)` for cross and self covariance, at two variances, on inputs with positive, negative, zero and mixed-sign values; matches GPy `update_gradients_full` to 1e-10 relative)
- [x] `Fixed`, `Precomputed`, and `WhiteHeteroscedastic` implemented in C++ with `DIMENSIONMATCH` / `BOUNDCHECK` guards, finite-difference gradient checks, and stream round-trip tests (`testGpyPhase1Kern`)
- [x] All four kernels exposed in `gpc.kern` and tested against GPy `v1.16.0rc2` for `K`, `Kdiag`, and cross-covariance zeros (`tests/test_cip004a_phase1_gpy_parity.py`)

## Implementation Notes

- `CIntegratedBrownianKern` already exists in `CKern.h`; check whether its parameterisation matches GPy `WienerVelocity` directly or needs a scaling factor.
- `Fixed` stores a fixed Gram matrix scaled by `variance`; `WhiteHeteroscedastic` stores a per-datum diagonal variance vector.

## Related

- CIP: 004A

## Progress Updates

### 2026-11-30

Task created from accepted CIP-004A.

### 2026-11-30 (implementation)

- Branch `cip004A-gpy-covariance-parity`.
- Added `CWienerVelocityKern`, `CFixedKern`, `CPrecomputedKern`, `CWhiteHeteroscedasticKern` (`CKern.h` / `CKern.cpp`), with stream factory entries, `typesCompatible`, `gpyComponentName`, and tensor guard for `fixed` / `whitehetero`.
- Stream type for WienerVelocity is `wienervelocity` (CIP table previously said `intbrownian`).
- Python: `wrap_gp.cpp` constructors and parameter setters; `gpc.kern.WienerVelocity`, `Fixed`, `Precomputed`, `WhiteHeteroscedastic`.
- Verification: `make USE_MATIO=1 testKern` (0 failures), `testSimKern`, `testParamPaths` pass; `testGpyPhase1Kern` passes; Python `tests/` 214 passed, 1 skipped (GPy 1.16.0rc2 from a `git archive` extract in `/tmp`, with deps in a `/tmp` target directory).
- Open: direct GPy gradient comparison for `WienerVelocity` (acceptance item above). Not yet committed.

### 2026-11-30 (gradient comparison)

- Added `test_wiener_velocity_gradients_match_gpy` to `tests/test_cip004a_phase1_gpy_parity.py`. GPy's `WienerVelocity` has only `variance`, so its gradient is `sum(cov * K / variance)`. The test compares `gpc.kern.WienerVelocity._grad_params` against `update_gradients_full` for cross and self covariance at variances 0.6 and 1.7, and checks the closed form `K / variance`. Inputs include zero, which both libraries map to zero covariance with any sign-mismatched partner.
- Result: agreement to display precision (e.g. −14.39680694 vs GPy −14.396806937 at variance 0.6). No C++ change was needed.
- `python/tests/test_cip004a_phase1_gpy_parity.py`: 15 passed.

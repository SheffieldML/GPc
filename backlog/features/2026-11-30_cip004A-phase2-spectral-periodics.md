---
id: "2026-11-30_cip004A-phase2-spectral-periodics"
title: "CIP-004A Phase 2: Implement PeriodicExponential, PeriodicMatern32, PeriodicMatern52"
status: "Ready"
priority: "Medium"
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

# Task: CIP-004A Phase 2 — Spectral Periodic Kernels

## Description

Implement Phase 2 of CIP-004A: GPy's truncated Fourier-series spectral periodic kernels (`PeriodicExponential`, `PeriodicMatern32`, `PeriodicMatern52`) in C++, stream serialisation, CIP-0014 paths, and `gpc.kern`.

## Acceptance Criteria

- [ ] `CPeriodicExpKern` (`periodicexp`), `CPeriodicMatern32Kern` (`periodicmatern32`), and `CPeriodicMatern52Kern` (`periodicmatern52`) implemented in C++ with `n_freq`, `lower`, `upper`, `variance`, `lengthscale`, `period`
- [ ] `testKern` / `checkGradients` and stream round-trip tests pass for all three
- [ ] `gpc.kern.PeriodicExponential`, `PeriodicMatern32`, `PeriodicMatern52` match GPy `v1.16.0rc2` (`K`, `Kdiag`, gradients) within `ndlutil::MATCHTOL`

## Implementation Notes

- Reference implementation in GPy `GPy/kern/src/periodic.py`.

## Related

- CIP: 004A

## Progress Updates

### 2026-11-30

Task created from accepted CIP-004A.

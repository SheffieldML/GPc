---
id: "2026-11-30_cip004A-phase4-symmetric-grid-split"
title: "CIP-004A Phase 4: Implement Symmetric, GridRBF, SplitKern, and DEtime (DiffGenomeKern)"
status: "Completed"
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

# Task: CIP-004A Phase 4 — `Symmetric`, `GridRBF`, `SplitKern`, `DEtime`

## Description

Implement Phase 4 of CIP-004A:
- `Symmetric` (`CSymmetricKern`, reflection-symmetry wrapper over a base `CKern`)
- `GridRBF` (`CGridRbfKern`)
- `SplitKern` (`CSplitKern`) and `DEtime` (`CDeTimeKern`, with `DiffGenomeKern` alias in `gpc.kern`)

## Acceptance Criteria

- [ ] All 4 kernels implemented in C++ with `checkGradients` and stream round-trip tests
- [ ] Exposed in `gpc.kern` (including `DiffGenomeKern = DEtime`)
- [ ] Parity tests match GPy `v1.16.0rc2` (`K`, `Kdiag`, gradients) within `ndlutil::MATCHTOL`

## Implementation Notes

- Reference implementations in GPy `symmetric.py`, `grid_kerns.py`, and `splitKern.py`.

## Related

- CIP: 004A

## Progress Updates

### 2026-11-30

Task created from accepted CIP-004A.

---
id: "2026-12-13_cip005B-phase1-primitives-cg"
title: "CIP-005B Phase 1: CMatrix primitives + CGp/LQ sparse glue"
status: "Completed"
priority: "High"
created: "2026-12-13"
last_updated: "2026-12-13"
category: "infrastructure"
related_cips: ["005B"]
owner: "Neil Lawrence"
dependencies: ["2026-12-13_cip005B-phase0-elemcount"]
tags:
- backlog
- performance
- cmatrix
- sparse
- cip005B
---

# Task: CIP-005B Phase 1 — primitives and CGp glue

## Description

Implement Parts 1 and 3 (`CGp` side) of [CIP-005B](../../cip/cip005B.md): audit E1 callers, add missing `CMatrix` primitives (vech, triangle/symmetrise, row gather/scatter, named maps/FMA as needed), rewrite LQ / `updateAD` / `gpCovGrads` / triangle helpers on those primitives, and move O(N) diagonal element loops (`CWhiteKern::compute`, stationary diagonal fill) into primitives.

## Acceptance Criteria

- [ ] Missing primitives added with CPU reference implementations and unit tests
- [ ] `lqBuildStackedIA`, `lqFormQ`, `lqFactorWide`, sparse gradient glue rewritten without size-growing element access
- [ ] O(N) diagonal host loops moved to primitives
- [ ] E1 gate: DTCVAR and FITC **RBF** outside-`CMatrix` counts identical at N=1000 and N=2000 (no NM term)
- [ ] Suites green under `CHECKS=full` and `RELEASE=1`; E1 before/after in PR

## Implementation Notes

- Locked design: `CNoise` block methods take `CMatrix` views when touched (full noise conversion may span phases)
- Touch: `CMatrix.{h,cpp}`, LQ helpers, `CGp` `updateAD` / `gpCovGrads`, white/stationary diagonal

## Related

- CIP: 005B

## Progress Updates

### 2026-12-13

Task created Ready on CIP-005B Accept.

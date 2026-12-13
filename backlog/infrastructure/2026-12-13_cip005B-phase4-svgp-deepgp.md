---
id: "2026-12-13_cip005B-phase4-svgp-deepgp"
title: "CIP-005B Phase 4: SVGP/DeepGP loops + workspaces out of kernels"
status: "In Progress"
priority: "High"
created: "2026-12-13"
last_updated: "2026-12-13"
category: "infrastructure"
related_cips: ["005B", "0009"]
owner: "Neil Lawrence"
dependencies: ["2026-12-13_cip005B-phase3-param-blocks"]
tags:
- backlog
- performance
- svgp
- deepgp
- cip005B
---

# Task: CIP-005B Phase 4 — SVGP/DeepGP and workspaces

## Description

Finish Parts 3 and 5 of [CIP-005B](../../cip/cip005B.md): rewrite remaining `CSvgp` / `CDeepGp` per-datum and packing loops on primitives; move kernel mutable scratch (`m_workKRect`, symmetric workspace) to model-owned workspaces passed into whole-matrix calls (CIP-0009 / CIP-002D QW7).

## Acceptance Criteria

- [ ] SVGP hot paths (`elboGrad`, marginals, expectedLogLikBatch, KL, …) without size-growing element access
- [ ] DeepGP `objectiveGradBatch` and related without size-growing element access
- [ ] Kernel scratch owned by model workspace, not kernel mutable fields on hot path
- [ ] E1 gate: SVGP and deep-GP rows lose N / NM / per-batch-point growth terms
- [ ] Suites green; E1 before/after in PR

## Implementation Notes

- Concurrency unchanged: one model per thread (REQ-0010)

## Related

- CIP: 005B, 0009

## Progress Updates

### 2026-12-13

Started: `marginalsGradAt` column scale via `scaleCol`; `packQGradsFromMS` uses `copySymmetric` before GEMM. Remaining: full SVGP/DeepGP E1 gates; workspaces out of kernels.

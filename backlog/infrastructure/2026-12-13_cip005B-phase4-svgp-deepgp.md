---
id: "2026-12-13_cip005B-phase4-svgp-deepgp"
title: "CIP-005B Phase 4: SVGP/DeepGP loops + workspaces out of kernels"
status: "Completed"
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

- [x] SVGP hot paths (`elboGrad`, marginals, expectedLogLikBatch, KL, …) without size-growing element access
- [x] DeepGP `objectiveGradBatch` and related without size-growing element access
- [x] Kernel scratch owned by model workspace, not kernel mutable fields on hot path
- [x] E1 gate: SVGP and deep-GP rows in `pairs-ci.txt` (asserted by Phase 5 `gate_pairs.py`)
- [x] Suites green (`CHECKS=full` `testSvgp`/`testDeepGp`); E1 before/after still CI `elemcount`

## Implementation Notes

- Concurrency unchanged: one model per thread (REQ-0010)

## Related

- CIP: 005B, 0009

## Progress Updates

### 2026-12-13

Started: `marginalsGradAt` column scale via `scaleCol`; `packQGradsFromMS` uses `copySymmetric` before GEMM. Remaining: full SVGP/DeepGP E1 gates; workspaces out of kernels.

### 2026-12-13

Rewrote remaining SVGP/DeepGP per-datum loops onto `CMatrix` primitives (`columnDotPairs`, gather, `scaleColsFrom`, `copyStridedFromCol0`, vech already in Phase 3). Kernel workspace move (`m_workKRect`) is still open. E1 reconfirm via `elemcount` CI.

### 2026-12-13

Moved stationary r²/K scratch to `CStationaryWork` (model-owned bind; `thread_local` fallback). GEMM fill uses `rowNormsSquared`/`addOuterSum`. E1 gate still CI `elemcount`.

### 2026-12-13

#241 merged with green DeepGP \(M\) pair. Task Completed.

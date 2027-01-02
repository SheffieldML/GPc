---
id: "2026-12-29_cip0068-phase0-svgp-accuracy"
title: "CIP-0068 Phase 0: train CSvgp with stages in single precision"
status: "Completed"
priority: "High"
created: "2026-12-29"
last_updated: "2027-01-01"
category: "infrastructure"
related_cips: ["0068"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- precision
- svgp
- numerics
---

# Task: CIP-0068 Phase 0: train CSvgp with stages in single precision

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

Confirm in `CSvgp` what the Python prototype found: that FP32 solves are safe in minibatch training. This must hold before rule 10 of `docs/target-architecture.md` is edited.

## Acceptance Criteria

- [x] FP64 and FP32 runs share minibatches; the yardstick is FP64 runs with different minibatches
- [x] Several seeds, both `natgrad_linalg` modes, jitter from 1e-4 to 1e-8
- [x] Evidence of which BLAS calls ran in FP32
- [x] Runs on demand (`workflow_dispatch`)
- [x] Outcome against the CIP decision rule recorded

## Implementation Notes

CSvgp itself does not change. FP32 is introduced by the benchmark executable.

## Related

- CIP: 0068

## Progress Updates

### 2026-12-29

Task created on acceptance of CIP-0068.

Run on the M2 with 500 steps. The rule is met for the solve and for solve and product, but not with the kernel in FP32. Left: a `workflow_dispatch` run at 1,500 steps.

### 2027-01-01

Run on Ubuntu at 1,500 steps over the full grid. Same verdicts as the M2: met for the solve, and for solve and product; not with the kernel in FP32. Recorded in `bench/precision/results/2027-01-01_ubuntu.md`.

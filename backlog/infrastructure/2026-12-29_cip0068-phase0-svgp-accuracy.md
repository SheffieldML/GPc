---
id: "2026-12-29_cip0068-phase0-svgp-accuracy"
title: "CIP-0068 Phase 0: train CSvgp with stages in single precision"
status: "Ready"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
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

- [ ] FP64 and FP32 runs share minibatches; the yardstick is FP64 runs with different minibatches
- [ ] Several seeds, both `natgrad_linalg` modes, jitter from 1e-4 to 1e-8
- [ ] Evidence of which BLAS calls ran in FP32
- [ ] Runs on demand (`workflow_dispatch`)
- [ ] Outcome against the CIP decision rule recorded

## Implementation Notes

CSvgp itself does not change. FP32 is introduced by the benchmark executable.

## Related

- CIP: 0068

## Progress Updates

### 2026-12-29

Task created on acceptance of CIP-0068.

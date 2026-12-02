---
id: "2026-12-02_cip0049-phase4-deep-eval"
title: "CIP-0049 Phase 4: deep GP trigger diagnostics and move gate"
status: "Completed"
priority: "High"
created: "2026-12-02"
last_updated: "2026-12-02"
category: "features"
related_cips: ["0049"]
owner: "Neil Lawrence"
dependencies: ["2026-12-02_cip0049-phase3-merge-moves"]
tags:
- backlog
- cip0049
- deepgp
- conditioning
---

# Task: CIP-0049 Phase 4 deep GP evaluation

## Description

Log merge-trigger conditions on multi-layer weight-space DeepGP models (CIP-0035 / CIP-0041 style). If natural training does not fire the trigger, do not pursue a deep move comparison; keep the move set off by default so the CIP-003F deep benchmark is unchanged.

## Acceptance Criteria

- [x] Harness logs per-layer cond / overlap / trigger on ≥2 deep configurations × seeds 7/13/29
- [x] Decision recorded: pursue deep moves, or report no natural trigger and leave moves off
- [x] Pytest covers the diagnostic path (clean: no sustained trigger; planted: fires at least once)

## Implementation Notes

- Reuse `layer_redundancy_report` from Phase 0
- Full-batch Adam for parity with Phase 0 / Phase 3 stuck regime
- CIP-003F gate is satisfied by default-off when deep moves are not pursued

## Related

- CIP: 0049
- Documentation: CIP-0049 Implementation Plan Phase 4

## Progress Updates

### 2026-12-02

Task created on `cip0049-phase4-deep-eval` (stacked on Phase 3).

### 2026-12-02 (complete)

Natural deep training: zero sustained triggers. Planted fires at init only. Deep move comparison not pursued; moves remain off by default (CIP-003F no-regression by default-off).

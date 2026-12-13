---
id: "2026-12-13_cip005B-phase2-kernel-contract"
title: "CIP-005B Phase 2: whole-matrix kernel contract + MLP bulk"
status: "Completed"
priority: "High"
created: "2026-12-13"
last_updated: "2026-12-13"
category: "infrastructure"
related_cips: ["005B", "002D"]
owner: "Neil Lawrence"
dependencies: ["2026-12-13_cip005B-phase1-primitives-cg"]
tags:
- backlog
- performance
- kernels
- mlp
- cip005B
---

# Task: CIP-005B Phase 2 — kernel contract and MLP ports

## Description

Implement Part 2 of [CIP-005B](../../cip/cip005B.md): make whole-matrix methods required; introduce `CElementwiseKern` adapter and `isBulkNative()`; deprecate `getGradX(vector<CMatrix*>&)`; port MLP family bulk grads / cotangent `gradX*`, then ARD stationary and priority kernels. Absorbs [2026-11-22_mlp-kern-bulk-grads](./2026-11-22_mlp-kern-bulk-grads.md).

Long-tail kernels may remain on the adapter indefinitely (`isBulkNative() == false`).

## Acceptance Criteria

- [ ] `CElementwiseKern` + `isBulkNative()` landed; element-wise-only kernels derive from adapter
- [ ] MLP `getGradParams` / cotangent input grads are bulk (no dominant per-pair scalar nest)
- [ ] Priority ARD/stationary/poly/coregionalize/periodic ports as listed in CIP, or explicitly left on adapter
- [ ] E1 gate: dense + DTCVAR **MLP** lose N²/NM growth
- [ ] `testKern` vs element oracle; `checkGradients`; no `bench-timing` median regression beyond noise (MLP expected faster)

## Implementation Notes

- Port order: MLP → ARD stationary → Linard/Poly/Coregionalize/StdPeriodic → remainder on adapter
- Absorbed task: `2026-11-22_mlp-kern-bulk-grads`

## Related

- CIP: 005B, 002D

## Progress Updates

### 2026-12-13

Task created Ready on CIP-005B Accept; owns MLP bulk-grads remainder.

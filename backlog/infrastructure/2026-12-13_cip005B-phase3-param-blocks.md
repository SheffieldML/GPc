---
id: "2026-12-13_cip005B-phase3-param-blocks"
title: "CIP-005B Phase 3: contiguous CMatrix parameter blocks + leaves"
status: "In Progress"
priority: "High"
created: "2026-12-13"
last_updated: "2026-12-13"
category: "infrastructure"
related_cips: ["005B", "005F", "0014", "0050"]
owner: "Neil Lawrence"
dependencies: ["2026-12-13_cip005B-phase2-kernel-contract"]
tags:
- backlog
- parameters
- parametertree
- cip005B
---

# Task: CIP-005B Phase 3 — contiguous parameter storage

## Description

Implement Part 4 of [CIP-005B](../../cip/cip005B.md): each `CTransformable` owns one contiguous parameter `CMatrix` plus leaf descriptors `{name, shape, offset, transforms, fixed mask, priors}`; non-virtual `getParam`/`setParam` + `onParamsChanged()`; array `CTransform` forms; block `getOptParams`/`setOptParams` through CIP-0050 projection; variational \(q(u)\) mean and packed Cholesky as leaves.

This unblocks Accept of [CIP-005F](../../cip/cip005F.md) (ParameterTree façade). Path APIs stay authoritative.

## Acceptance Criteria

- [ ] Contiguous `CMatrix` param blocks + leaf descriptors on transformables
- [ ] Array transforms; block get/setOptParams via ties/fixes
- [ ] Variational packing loops replaced by block/triangle copies
- [ ] E1 gate: deep-GP rows lose M²-per-output packing terms
- [ ] `testParamPaths`, CIP-0050 tie tests, CIP-004D prior tests pass; `.model` round-trips byte-identical

## Implementation Notes

- Locked design: storage is `CMatrix` + separate leaf list (not a new buffer type)
- Paths resolve to `(leaf, flat index)`; no ParameterTree naming/flatten (that is 005F)

## Related

- CIP: 005B (Part 4), 005F (follow-on Accept), 0014, 0050, 004D

## Progress Updates

### 2026-12-13

Foundation landed: `CParamLeaf`, `paramBlock` / `onParamsChanged` / array `CTransform::{atox,xtoa,gradfact}`, get/setParams prefer block when active, `CWhiteKern` pilot leaf+block. Remaining: migrate kernels/noise/variational families; deep-GP E1 packing gate; then Accept CIP-005F.

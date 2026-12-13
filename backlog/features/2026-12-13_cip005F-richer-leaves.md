---
id: "2026-12-13_cip005F-richer-leaves"
title: "CIP-005F Phase A: richer CParamLeaf (transforms, fixed, priors)"
status: "Completed"
priority: "High"
created: "2026-12-13"
last_updated: "2026-12-13"
category: "features"
related_cips: ["005F", "005B", "0014", "004D"]
owner: "Neil Lawrence"
dependencies: ["2026-12-13_cip005B-phase3-param-blocks"]
tags:
- backlog
- parametertree
- cip005F
---

# Task: CIP-005F Phase A — richer C++ leaves

## Description

Complete GPy `ParameterTree.Leaf` fields on [`CParamLeaf`](../../CTransform.h) **before** nesting or the Python façade ([CIP-005F](../../cip/cip005F.md) Phase A).

Values stay a view into `paramBlock` (`offset` + `size`). Attach non-owning pointers to existing `CTransform` / `CDist` objects plus local index lists; copy the fix mask. Do not duplicate the parameter vector onto the leaf.

## Acceptance Criteria

- [x] `CParamLeaf` has `size`, `transforms`, `fixed`, `priors` as specified in CIP-005F
- [x] `initParamBlockLeaves` / a sync helper fills those fields from `transArray`, priors, and fix state
- [x] MLPARD `inputScale` remains one leaf of size `d` with attachments over local indices
- [x] Compound leaves still partition the flat block (no `Node` yet)
- [x] `testParamPaths` (or equivalent) asserts leaf metadata matches the indexed lists
- [x] SCG/HMC still use `transArray` / indexed priors (no inner-loop rewrite required)

## Implementation Notes

- Avoid `vector<bool>` for `fixed`
- Pointers are non-owning; lifetime follows existing transform/prior ownership
- Stream format unchanged (derived metadata)

## Related

- CIP: 005F
- Follow-on: `2026-12-13_cip005F-parametertree-facade` (Phases B–C)

## Progress Updates

### 2026-12-13

Task created after deciding richer C++ leaves land first, in CIP-005F rather than reopening CIP-005B.

### 2026-12-13 (implementation)

Completed on `cip005F-richer-leaves`. `make CHECKS=full testParamPaths` green. `CParamLeaf` schema, `syncParamLeavesFromIndexLists`, MLPARD vector leaf grouping. Phase B `Node` is a separate task.

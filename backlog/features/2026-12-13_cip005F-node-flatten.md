---
id: "2026-12-13_cip005F-node-flatten"
title: "CIP-005F Phase B: CParamNode nesting and flatten order"
status: "Completed"
priority: "High"
created: "2026-12-13"
last_updated: "2026-12-13"
category: "features"
related_cips: ["005F", "0050", "0014"]
owner: "Neil Lawrence"
dependencies: ["2026-12-13_cip005F-richer-leaves"]
tags:
- backlog
- parametertree
- cip005F
---

# Task: CIP-005F Phase B — C++ Node and flatten

## Description

Add nested `CParamNode` over the Phase A leaf list, path → `(leaf, local index)`, and flatten/unflatten matching unconstrained optimiser order with CIP-0050-style tie reduction (followers omitted; unflatten broadcasts).

## Acceptance Criteria

- [x] `CParamNode` nests compound children in GPy component order
- [x] `resolveParamTreePath` maps CIP-0014 paths onto `(leaf, local)`
- [x] `flattenParamTree` matches `getTransParams` when nothing is fixed or tied
- [x] Fixed entries and tied followers are dropped; unflatten round-trips and broadcasts
- [ ] Python façade still Phase C

## Related

- CIP: 005F

## Progress Updates

### 2026-12-13

In Progress on `cip005F-phase-b-node` after Phase A merge (#242).

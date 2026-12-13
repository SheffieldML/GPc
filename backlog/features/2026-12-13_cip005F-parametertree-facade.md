---
id: "2026-12-13_cip005F-parametertree-facade"
title: "CIP-005F: Python ParameterTree façade (naming, flatten, pytree)"
status: "Completed"
priority: "High"
created: "2026-12-13"
last_updated: "2026-12-13"
category: "features"
related_cips: ["005F", "005B", "005C", "0014", "0050"]
owner: "Neil Lawrence"
dependencies: ["2026-12-13_cip005B-phase3-param-blocks", "2026-12-13_cip005F-richer-leaves"]
tags:
- backlog
- parametertree
- python
- gpy
- cip005F
---

# Task: CIP-005F — ParameterTree façade

## Description

Implement [CIP-005F](../../cip/cip005F.md) Phases B–C: naming, nesting, flatten order, and Python/JAX pytree registration on top of Phase A richer `CParamLeaf` storage. Path get/set and ties remain authoritative.

## Acceptance Criteria

- [x] Paths resolve to `(leaf, flat index)` on contiguous blocks
- [x] Python `ParameterTree` (or equivalent) with flatten/unflatten, priors, fixes, transforms per leaf
- [x] Round-trip tests; tie groups survive; path aliases hit the same leaf storage
- [x] Capability matrix / CIP-005C Wave 3 checklist updated

## Implementation Notes

- Do not reimplement paramz; match GPy 1.20 ParameterTree leaf schema
- Storage already exists from CIP-005B Phase 3 (priority kernels + White/Bias/Cmpnd)

## Related

- CIP: 005F, 005B, 005C

## Progress Updates

### 2026-12-13

Task spawned on CIP-005F Accept after Phase 3 packing/leaves PR.

### 2026-12-13 (Phase C)

`gpc.core.ParameterTree` + `kern_param_tree` bindings; `GPRegression.parameter_tree()` / `opt_params()`. Remaining: round-trip tests on the built extension; paths already resolve in C++ (Phase B).

### 2026-12-13 (merged)

Phases A–C on `main` (#242, #243, #244). Task Completed; CIP-005F Closed.

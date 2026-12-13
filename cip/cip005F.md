---
author: "Neil Lawrence"
created: "2026-12-12"
id: "005F"
last_updated: "2026-12-13"
status: "Accepted"
compressed: false
related_requirements: ["0024", "0008", "000E"]
related_cips: ["005C", "005B", "0050", "0014"]
tags:
- cip
- parametertree
- pytree
- gpy
- python
- facade
title: "Python ParameterTree façade aligned with GPy post-paramz"
---

# CIP-005F: Python `ParameterTree` façade aligned with GPy post-paramz

> CIPs describe HOW to achieve requirements (WHAT). This CIP implements Wave 3 of [CIP-005C](./cip005C.md) / [REQ-0024](../requirements/req0024_gpy-116-full-equivalence.md): expose GPc parameters in the shape of GPy 1.20’s `ParameterTree` (GPy CIP-0017), not a `paramz` clone.

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work
- [ ] In Progress - Actively being implemented
- [ ] Implemented - Work complete, awaiting verification
- [ ] Closed - Verified and complete
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

[CIP-005B](./cip005B.md) Part 4 introduces contiguous parameter blocks with leaf descriptors `{name, shape, offset, transforms, fixed mask, priors}` matching GPy’s `ParameterTree.Leaf`. This CIP adds naming, nesting, flatten order, and Python/JAX pytree registration on top of that storage. Path get/set ([CIP-0014](./cip0014.md)) and path ties ([CIP-0050](./cip0050.md)) remain authoritative.

**Scheduling:** Gated on GPyc `0.1.0` and CIP-005B Part 4. Both landed 2026-12-13 (Phase 3 packing + priority leaves).

## Motivation

- GPy is removing `paramz`; cloning it would force a second migration.
- REQ-0024 API identity for parameters means matching GPy’s destination surface.

## Detailed Description

1. Resolve CIP-0014 paths to `(leaf, flat index)` on contiguous blocks.
2. Python `gpc.core.ParameterTree` (or equivalent) with flatten / unflatten, priors, fixes, transforms per leaf.
3. Optional attribute sugar over tree paths (no mutable paramz graph).
4. Regex indexing only if GPy’s post-paramz surface still provides an equivalent; otherwise path globs.
5. Document migration: GPy 1.16 paramz notebooks → path/`ParameterTree` once.

### Non-goals

- Reimplementing `paramz.Parameterized` / `IndexOperations`.
- Device backends (REQ-0016).

## Implementation Plan

1. Wait for CIP-005B Part 4. (done)
2. Accept → backlog for tree naming + Python binding. (this update)
3. Parity tests against GPy 1.20 ParameterTree leaf schema / flatten order once GPy publishes that API.
4. Update matrix; Close.

## Backward Compatibility

- Additive. Existing path APIs unchanged.

## Testing Strategy

- Round-trip flatten/unflatten; tie groups survive; facade `get_by_path` aliases resolve to the same leaf storage.

## Related Requirements

- [REQ-0024](../requirements/req0024_gpy-116-full-equivalence.md), [REQ-0008](../requirements/req0008_gpy-like-parameter-access.md)

## Implementation Status

- [x] Draft Proposed (Wave 3 placeholder)
- [x] Accept after CIP-005B Part 4 / `0.1.0`
- [ ] Implement tree + Python
- [ ] Close

## Progress Updates

### 2026-12-12
Proposed under CIP-005C Wave 3; implementation gated.

### 2026-12-13
Accepted: CIP-005B Phase 3 landed contiguous `paramBlock` + `CParamLeaf` on priority kernels and variational packing primitives. Backlog: `2026-12-13_cip005F-parametertree-facade`.

## References

- GPy CIP-0017 / `parameter_tree.py` on GPy `main` (1.20 line)
- [CIP-005B](./cip005B.md) Part 4

---
author: "Neil Lawrence"
created: "2026-12-12"
id: "005F"
last_updated: "2026-12-23"
status: "Closed"
compressed: true
related_requirements: ["0024", "0008", "000E"]
related_cips: ["005C", "005B", "0050", "0014", "004D"]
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
- [x] In Progress - Actively being implemented (worktree `GPc-cip005F` / `cip005F-phase-c-python`)
- [x] Implemented - Phases A–C on `main` (#242, #243, #244)
- [x] Closed - Verified and complete (compressed 2026-12-23)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

[CIP-005B](./cip005B.md) Part 4 landed a contiguous `paramBlock` and a thin `CParamLeaf` (`name`, optional `shape`, `offset`). GPy 1.20 `ParameterTree.Leaf` also carries `values`, `transforms`, `fixed`, and `priors`. This CIP first **completes that leaf schema in C++** (values remain a view into `paramBlock`, not a second copy), then adds naming, nesting, flatten order, and the Python/JAX façade. Path get/set ([CIP-0014](./cip0014.md)) and path ties ([CIP-0050](./cip0050.md)) remain authoritative.

**Scheduling:** Gated on GPyc `0.1.0` and CIP-005B Part 4 (both landed 2026-12-13). **Phase A is richer C++ leaves**; Python comes after.

## Motivation

- GPy is removing `paramz`; cloning it would force a second migration.
- REQ-0024 API identity for parameters means matching GPy’s destination surface.

## Detailed Description

GPy `Leaf` (CIP-0017, `parameter_tree.py` on GPy `main`):

| Field | GPy | GPc after Phase A |
|---|---|---|
| `name` | hierarchy name | existing `CParamLeaf::name` |
| `shape` | array shape | existing `shape` (`empty`/`{1}` = scalar) |
| `values` | copy of the array | **view**: `offset` + `size` into `paramBlock` (no second buffer) |
| `transforms` | `(transformation, local_indices)` | non-owning `CTransform*` + local indices (same objects as `transArray`) |
| `fixed` | boolean mask | `vector<char>` of length `size` (avoid `vector<bool>`) |
| `priors` | `(prior, local_indices)` | non-owning `CDist*` + local indices (same objects as `CRegularisable`) |

**Why not copy values onto the leaf?** CIP-005B’s rule is one contiguous block for the optimiser and a later device upload. Duplicating leaf arrays would fight that. GPy’s frozen tree is a snapshot; GPc’s leaf is a descriptor of live storage.

**Phase A (C++, this first increment):**

1. Extend `CParamLeaf` with `size`, `transforms`, `fixed`, `priors`.
2. `syncParamLeavesFromIndexLists()` fills those fields from `CParamTransforms::transArray`, the model/kernel fix mask, and `CRegularisable` prior attachments. Call it from `initParamBlockLeaves` and after `addTransform` / `fix` / `addPrior` on objects that already have an active block.
3. Keep `transArray` and indexed priors as the SCG/HMC source of truth in Phase A. Leaves are the inspectable schema; rewriting `getTransParams` to walk leaves is Phase A-optional if it stays off the inner loop.
4. Vector leaves already used by `CMlpardKern` (`inputScale` shape `{d}`) must attach one transform/prior/fix mask across local indices, not explode into `d` scalar leaves.
5. Compounds stay flat in Phase A: one `paramBlock`, leaves covering the concatenated children (current `initParamBlockLeaves` behaviour). Nested `Node` is Phase B.

**Phase B:** `Node` (named children in paramz/GPy order), path → `(leaf, local index)`, flatten/unflatten of the C++ tree matching `optimizer_array` / CIP-0050 tie reduction.

**Phase C:** Python `gpc.core.ParameterTree` (or equivalent), optional JAX pytree registration, attribute sugar, GPy 1.16 notebook migration note.

### Non-goals

- Reimplementing `paramz.Parameterized` / `IndexOperations`.
- Device backends (REQ-0016).
- Universal non-virtual `getParam`/`setParam` (deferred from CIP-005B).

## Implementation Plan

1. Wait for CIP-005B Part 4. (done)
2. Accept → backlog. (done)
3. **Phase A:** richer `CParamLeaf` + sync from existing transform/fix/prior lists; `testParamPaths` coverage.
4. Phase B: C++ `Node` + flatten order.
5. Phase C: Python façade; parity vs GPy 1.20 `ParameterTree` once that API is the published surface.
6. Update capability matrix; Close.

## Backward Compatibility

- Additive. Existing path APIs, `transArray`, and CIP-0050 ties unchanged in Phase A.
- Stream `.model` format unchanged (leaves are derived metadata).

## Testing Strategy

- Phase A: after `setInitParam`, leaf transform/prior/fix attachments match the indexed lists; MLPARD `inputScale` is one leaf of size `d`; compound leaves cover every coordinate exactly once.
- Later: flatten/unflatten round-trip; tie groups survive; façade `get_by_path` aliases resolve to the same leaf storage.

## Related Requirements

- [REQ-0024](../requirements/req0024_gpy-116-full-equivalence.md), [REQ-0008](../requirements/req0008_gpy-like-parameter-access.md)

## Implementation Status

- [x] Draft Proposed (Wave 3 placeholder)
- [x] Accept after CIP-005B Part 4 / `0.1.0`
- [x] Phase A: richer C++ `CParamLeaf` (transforms, fixed, priors; values as `paramBlock` view)
- [x] Phase B: C++ `Node` + flatten order
- [x] Phase C: Python `ParameterTree` / pytree
- [x] Close

## Progress Updates

### 2026-12-12
Proposed under CIP-005C Wave 3; implementation gated.

### 2026-12-13
Accepted: CIP-005B Phase 3 landed contiguous `paramBlock` + `CParamLeaf` on priority kernels and variational packing primitives. Backlog: `2026-12-13_cip005F-parametertree-facade`.

### 2026-12-13 (richer leaves)

Phase A added to this CIP: complete GPy `Leaf` fields on `CParamLeaf` in C++ before nesting or Python. Values stay a view into `paramBlock`. Backlog: `2026-12-13_cip005F-richer-leaves`.

### 2026-12-13 (Phase A implementation)

In Progress on worktree `GPc-cip005F` / branch `cip005F-richer-leaves`. `CParamLeaf` now carries `size`, grouped `transforms`, `fixed`, and `priors`. `syncParamLeavesFromIndexLists` fills them from `transArray`, `paramFixed`, and `CRegularisable` (compounds walk children). SCG/HMC still use `transArray`.

### 2026-12-13 (Phase B)

`CParamNode` nests leaves by dotted `getParamName` (GPy component order). `flattenParamTree` / `unflattenParamTree` emit unconstrained free coordinates and honour kernel-level ties (`setParamTreeTie`) the way CIP-0050 reduces `getOptParams`. Path resolution reuses CIP-0014 `paramIndex`. Python remains Phase C.

### 2026-12-13 (Phase C)

Python `gpc.core.ParameterTree` (`Leaf` / `Node`, `from_kern` / `from_model`, `flatten` / `unflatten`, optional JAX pytree). Kernel snapshots call `kern_param_tree`; `GPRegression.parameter_tree().flatten()` matches `getOptParams`. Capability matrix row is `ok` (snapshot façade; not paramz). Merged as #244.

### 2026-12-13 (Closed)

Phases A–C verified on `main` (#242, #243, #244 including wheel ELBO tolerance). Closed with `compressed: false`. Formal docs already live in [param-paths.md](../docs/param-paths.md); compression can fold this CIP later.

## References

- GPy CIP-0017 / `parameter_tree.py` on GPy `main` (1.20 line)
- [CIP-005B](./cip005B.md) Part 4
- [CIP-0014](./cip0014.md), [CIP-0050](./cip0050.md), [CIP-004D](./cip004D.md)
- GPy `Leaf` / `Node` in `GPy/core/parameterization/parameter_tree.py` (`main`)

### 2026-12-23 (Compression)
Distilled into formal docs: [docs/param-paths.md](../docs/param-paths.md#parametertree-cip-005f) and [docs/python-facade.md](../docs/python-facade.md). Marked `compressed: true`.

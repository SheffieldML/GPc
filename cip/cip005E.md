---
author: "Neil Lawrence"
created: "2026-12-12"
id: "005E"
last_updated: "2026-12-12"
status: "Closed"
compressed: true
related_requirements: ["0024", "000E"]
related_cips: ["005C", "001D", "0027"]
tags:
- cip
- ivm
- python
- facade
- classification
- gpy
title: "gpc.IVM façade over native CIvm"
---

# CIP-005E: `gpc.IVM` façade over native `CIvm`

> CIPs describe HOW to achieve requirements (WHAT). This CIP implements Wave 1 of [CIP-005C](./cip005C.md) / [REQ-0024](../requirements/req0024_gpy-116-full-equivalence.md): expose the Informative Vector Machine through the Python façade.

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work (2026-12-12)
- [x] In Progress - Actively being implemented
- [x] Implemented - Work complete, awaiting verification
- [x] Closed - Verified and complete (2026-12-12)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

Native `./ivm` and tutorials ([docs/tutorials/ivm_unitsquare.md](../docs/tutorials/ivm_unitsquare.md)) already provide large-\(N\) active-set classification. There is no `gpc` wrapper. This CIP adds a thin pybind layer and `gpc.models.IVM` for construct / select / predict / path-style parameter access where `CIvm` already supports optimisation.

## Motivation

- Completes Wave 1 classifier parity alongside [CIP-005D](./cip005D.md).
- Meets GPy users who expect an IVM-style active-set path in Python (GPc’s historical strength).

## Detailed Description

- `wrap_ivm.cpp` / `PyIvm` owning `CMatrix` X/Y, `CKern`, `CNoise` (probit / ncnm as supported by CLI), `CIvm`.
- Methods: `select_points` / `optimize` (kernel/noise params after active set as native), `predict` / `predict_proba` / `latent_mean_var`, `__str__` / `describe` where feasible.
- `gpc.models.IVM` and export from `gpc` / `gpc.models`.
- Smoke pytest on a tiny 2-D separable problem; document that CLI remains the primary large-\(N\) teaching path.

### Non-goals

- Replacing IVM White softener semantics ([CIP-0027](./cip0027.md)).
- Full GPy API identity if GPy lacks a first-class IVM model in 1.16 — expose GPc’s IVM under a clear name.

## Implementation Plan

1. pybind `PyIvm` + CMake sources.
2. Pure-Python `gpc.models.IVM` convenience.
3. Pytest smoke + docs / matrix update.
4. Close.

## Backward Compatibility

- Additive.

## Testing Strategy

- Tiny synthetic classification: select active set, predict labels, no crash; compare to native CLI on same seed when practical.

## Related Requirements

- [REQ-0024](../requirements/req0024_gpy-116-full-equivalence.md), [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md)

## Implementation Status

- [x] `wrap_ivm` + module export
- [x] `gpc.models.IVM` / `gpc.IVM`
- [x] Pytest + docs / matrix; Close

## Progress Updates

### 2026-12-12
Closed: IVM façade + tests green; teaching script `python/examples/ivm_unitsquare.py`.

### 2026-12-12
Spawned from CIP-005C Accept; In Progress.


### 2026-12-12 (Compression)
Distilled into formal docs: [docs/optimisers.md](../docs/optimisers.md), [docs/python-facade.md](../docs/python-facade.md), and related tutorials / capability matrix. Marked `compressed: true`.

## References

- `CIvm.h` / `ivm.cpp`; tutorials `ivm_unitsquare`

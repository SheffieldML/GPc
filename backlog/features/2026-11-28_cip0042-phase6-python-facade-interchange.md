---
id: "2026-11-28_cip0042-phase6-python-facade-interchange"
title: "Python `gpc.mappings`, `mean_function=` and interchange field"
status: "Completed"
priority: "Medium"
created: "2026-11-28"
last_updated: "2026-11-28"
category: "features"
related_cips: ["0042"]
owner: "Neil Lawrence"
dependencies: ["2026-11-28_cip0042-phase3-svgp-and-mappings"]
tags:
- backlog
- mean-function
- gpy
---

# Task: Python `gpc.mappings`, `mean_function=` and interchange field

> Implements a phase of [CIP-0042](../../cip/cip0042.md).

## Description

Add `gpc.mappings` mirroring `GPy.mappings` (including `+`), `mean_function=` on the regression models with GPy-style validation, plotting of the mean contribution, an interchange schema field, and documentation.

## Acceptance Criteria

- [x] A GPy script using `mean_function=` runs in `gpc` with only the import changed (`mean_function=` with GPy-named mappings on `GPRegression`, `SparseGPRegression`, `GPClassification`)
- [x] Dimension-mismatch raises `ValueError` naming both dimensions
- [x] Python tests for `+` composition and prediction with a mean (`python/tests/test_mean_function.py`)
- [x] Interchange round-trip of a model with a nested additive mean (`python/tests/test_interchange_mean.py`, `testInterchange`)
- [x] Docs page for mean functions (`docs/mean-functions.md`)

## Implementation Notes

Interchange field is coordinated with REQ-000A. Stream versioning per the ecosystem-interoperability tenet.

## Related

- CIP: 0042

## Progress Updates

### 2026-11-28

Task created from the accepted CIP-0042.

### 2026-11-29 (completed)

`gpc.mappings` mirrors `GPy.mappings` (Constant, Linear, Identity, MLP, PiecewiseLinear, Kernel, Additive via `+`, Compound via `.then`). The C++ constructors take a spec dict and validate dimensions (`ValueError` naming both). `mean_function_values(Xtest)` exposes mu on all three models and `plot_1d` draws it. Interchange: `CInterchange` reads and writes `mean.constant` (function form), `mean.linear`, `mean.identity`, `mean.additive`, `mean.compound`; the legacy `mean.constant` bias is unchanged. The schema addition still needs agreement in gp-scuderia (REQ-000A). Mlp, kernel and piecewise means are not in the wire format; export refuses them naming the type. Full Python suite: 209 passed, 2 skipped.

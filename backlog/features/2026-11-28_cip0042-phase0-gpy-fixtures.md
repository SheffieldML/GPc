---
id: "2026-11-28_cip0042-phase0-gpy-fixtures"
title: "GPy reference fixtures for mean functions"
status: "Completed"
priority: "High"
created: "2026-11-28"
last_updated: "2026-11-28"
category: "features"
related_cips: ["0042"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- mean-function
- gpy
---

# Task: GPy reference fixtures for mean functions

> Implements a phase of [CIP-0042](../../cip/cip0042.md).

## Description

Generate deterministic GPy reference fixtures for `GPRegression` with `Constant`, `Linear` and `Additive(Linear, Constant)` means: optimised parameters, log marginal likelihood, gradients, predictive mean and variance at fixed test points. Extend later to `SparseGPRegression` (VarDTC), SVGP and EP.

## Acceptance Criteria

- [x] `scripts/gen_mean_fixtures.py` runs against the local GPy checkout with fixed seeds and regenerates identical fixtures
- [x] A README beside the fixtures records the GPy commit used
- [x] Fixtures cover Constant, Linear, Additive and a multi-output case

## Implementation Notes

Fixtures live under `testdata/mean/` as dense CSV plus `.model`-style parameter files (interoperability tenet), not `.mat`. GPy is not importable in the system Python; use a venv with the checkout at `/private/tmp/gpy_main` on `PYTHONPATH`.

## Related

- CIP: 0042

## Progress Updates

### 2026-11-28

Task created from the accepted CIP-0042.

### 2026-11-28 (later)

Delivered `scripts/gen_mean_fixtures.py` and `testdata/mean/` (five cases: constant, linear, additive; 1-3 inputs, 1-2 outputs). Regeneration is byte-identical. The GPy checkout at `/private/tmp/gpy_main` is not a git repository, so the commit is recorded as `unknown`; the GPy version (1.15.0) is recorded. Run with `PYTHONPATH=/private/tmp/gpy_main .venv-gpy/bin/python scripts/gen_mean_fixtures.py` (the venv holds numpy, scipy, paramz, six, decorator and is not committed).

Finding for Phase 1 paths: GPy's flat parameter names put the mapping under `mapping`, for example `GP_regression.mapping.linmap.A` and `GP_regression.mapping.constmap.C`; an `Additive` exposes both children under `mapping`. CIP-0042 D5 says `constmap.C`; GPc paths should be `mapping.constmap.C` to match.

---
id: "2026-11-28_cip0042-phase0-gpy-fixtures"
title: "GPy reference fixtures for mean functions"
status: "Ready"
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

- [ ] `scripts/gen_mean_fixtures.py` runs against the local GPy checkout with fixed seeds and regenerates identical fixtures
- [ ] A README beside the fixtures records the GPy commit used
- [ ] Fixtures cover Constant, Linear, Additive and a multi-output case

## Implementation Notes

Fixtures live under `testdata/mean/` as dense CSV plus `.model`-style parameter files (interoperability tenet), not `.mat`. GPy is not importable in the system Python; use a venv with the checkout at `/private/tmp/gpy_main` on `PYTHONPATH`.

## Related

- CIP: 0042

## Progress Updates

### 2026-11-28

Task created from the accepted CIP-0042.

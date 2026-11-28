---
id: "2026-11-28_cip0042-phase6-python-facade-interchange"
title: "Python `gpc.mappings`, `mean_function=` and interchange field"
status: "Proposed"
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

- [ ] A GPy script using `mean_function=` runs in `gpc` with only the import changed
- [ ] Dimension-mismatch raises `ValueError` naming both dimensions
- [ ] Python tests for `+` composition and prediction with a mean
- [ ] Interchange round-trip of a model with a nested additive mean
- [ ] Docs page for mean functions

## Implementation Notes

Interchange field is coordinated with REQ-000A. Stream versioning per the ecosystem-interoperability tenet.

## Related

- CIP: 0042

## Progress Updates

### 2026-11-28

Task created from the accepted CIP-0042.

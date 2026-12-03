---
id: "2026-11-25_cip0016-phase-a-gpc-io"
title: "CIP-0016: Phase A: GPc read/write of the shared format"
status: "Completed"
priority: "High"
created: "2026-11-25"
last_updated: "2026-12-03"
category: "features"
related_cips: ["0016"]
owner: "Neil Lawrence"
dependencies: ["2026-11-25_cip0016-phase0-publish"]
tags:
- backlog
- interop
- gp-scuderia
---

# Task: CIP-0016 Phase A: GPc read/write of the shared format

## Description

Pin gp-scuderia; write/read FTC Gaussian regression with compound kernels via the registry and CIP-0014 conversions; load happens off the SCG path; `.model` untouched; negative tests for unknown type, truncated params, dimension mismatch.

## Acceptance Criteria

- [x] A0: Python adapter `gpc.interchange` matches goldens' `x-reference` (done 2026-11-25)
- [x] A1: C++ `CInterchange` reads and writes the JSON twin; `testInterchange` checks both goldens against `x-reference` and rejects unknown type, wrong dimension, wrong schema version, missing data, truncated parameters
- [x] A1: no new required dependency (vendored header-only parser; YAML optional); load off the SCG path
- [x] A2: `gp learn --from model.json`, `gp export`, `gp import`; `.model` untouched
- [x] A3: Python delegates to A1; `gp-scuderia/scripts/conformance.sh` covers the C++ path

## Implementation Notes

Mapping rules to implement in C++ (reference: `python/gpc/interchange.py`): `lengthscale` to `inverseWidth` (1/l^2); ARD as `rbfard` with `inverseWidth = min(l)^-2` and `inputScale_j = (min l / l_j)^2`; sparse noise via `beta = 1/variance`; FTC with `kern.white` enables white-plus-likelihood noise (`allowWhiteAndLikelihoodNoise`); zero mean.

## Related

- CIP: 0016
- Requirement: 000A

## Progress Updates

### 2026-11-25
Task created with Ready status on acceptance of CIP-0016.

### 2026-11-25 (later)
Status In Progress. A0 done. Scope split into A0 to A3 after deciding C++ is the canonical implementation (CIP-0016 decision 10).

### 2026-11-25
A1 complete: `CJson.{h,cpp}`, `CInterchange.{h,cpp}`, `testInterchange.cpp`; conformance.sh runs the C++ path. A2 (CLI) and A3 (Python delegation) remain.

### 2026-11-26
A2 complete: CLI commands in `gp.cpp`, export in `CInterchange`. Fixed `.model` hex-float read bug in `CMatrix`. A3 remains.

### 2026-11-26
A3 complete: `gpc.interchange` delegates to `CInterchange` through `_gpc.InterchangeModel`; conformance covers the CLI.

### 2026-12-03
Marked Completed (Phase A merged earlier via #155).

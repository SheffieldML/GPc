---
id: "2026-12-22_cip0066-phase2-aperiodic-matern"
title: "CIP-0066 Phase 2: AperiodicMatern32/52 kernels"
status: "Ready"
priority: "Medium"
created: "2026-12-22"
last_updated: "2026-12-22"
category: "features"
related_cips: ["0066"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- gpy
- "1.20"
- kernel
- matern
---

# Task: CIP-0066 Phase 2: AperiodicMatern32/52 kernels

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

Add the aperiodic Matérn 3/2 and 5/2 kernels that GPy CIP-001C upstreams (PeerJ CS 2:e50) as `CKern` subclasses, with a `gpc.kern` façade, matching GPy's parameterisation and names.

## Acceptance Criteria

- [ ] `CKern` subclasses with `compute`, diagonal, parameter gradients and input gradients; `checkGradients` passes
- [ ] Stream I/O round-trip (`writeParamsToStream` / `readParamsFromStream`) and `equals` within `ndlutil::MATCHTOL`
- [ ] `gpc.kern` constructors named to match GPy; usable inside compound kernels
- [ ] Parity against GPy's implementation (covariance and gradients) within `MATCHTOL` on fixed inputs
- [ ] Capability-matrix row moves to `ok`

## Implementation Notes

Read GPy CIP-001C and its implementation for the exact parameterisation before writing code. GPy CIP-001C is In Progress; if GPy moves it to 1.20.x at the 2027-01-11 checkpoint, this task can still land, but the matrix row becomes `deferred (1.20.x)` for the 0.2.0 gate.

## Related

- CIP: 0066
- GPy CIP-001C

## Progress Updates

### 2026-12-22

Task created with Ready status after CIP-0066 Accepted.

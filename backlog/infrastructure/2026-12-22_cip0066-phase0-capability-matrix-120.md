---
id: "2026-12-22_cip0066-phase0-capability-matrix-120"
title: "CIP-0066 Phase 0: GPy 1.20 capability matrix and checker pin"
status: "Ready"
priority: "High"
created: "2026-12-22"
last_updated: "2026-12-22"
category: "infrastructure"
related_cips: ["0066"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- gpy
- "1.20"
- parity
- capability-matrix
---

# Task: CIP-0066 Phase 0: GPy 1.20 capability matrix and checker pin

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

Create `docs/gpy-120-capability-matrix.md` from the 1.16 matrix, adding the GPy 1.20 rows listed in CIP-0066 (sparse `lq` default, AperiodicMatern32/52, `LFM1` deprecation, paramz warnings, MCMC priors default, `ParameterTree`, and the conditional rows for GPy CIP-0018 / 0019 / 001A). Teach `python/scripts/check_capability_matrix.py` to check against the 1.20 pin while keeping the 1.16 check.

## Acceptance Criteria

- [ ] `docs/gpy-120-capability-matrix.md` exists, pinned to GPy 1.20.0, with a `deferred (1.20.x)` status for rows GPy moves out of 1.20.0
- [ ] Sparse default row reads `missing` until Phase 3 lands; AperiodicMatern row reads `missing` until Phase 2
- [ ] `check_capability_matrix.py` validates both the 1.16 and 1.20 matrices; CI runs both
- [ ] `docs/python-facade.md` links the 1.20 matrix

## Implementation Notes

Keep the 1.16 matrix unchanged: REQ-0024 is Validated against it. The 1.20 matrix only needs rows for surfaces that 1.20 adds or changes; link back to the 1.16 matrix for the rest.

## Related

- CIP: 0066
- Documentation: `docs/gpy-116-capability-matrix.md`, `python/scripts/check_capability_matrix.py`

## Progress Updates

### 2026-12-22

Task created with Ready status after CIP-0066 Accepted.

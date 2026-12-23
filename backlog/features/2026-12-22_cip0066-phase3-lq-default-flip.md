---
id: "2026-12-22_cip0066-phase3-lq-default-flip"
title: "CIP-0066 Phase 3: flip the sparse default to lq; MCMC priors parity; 1.20 validation rows"
status: "Proposed"
priority: "High"
created: "2026-12-22"
last_updated: "2026-12-23"
category: "features"
related_cips: ["0066", "0056", "0060"]
owner: "Neil Lawrence"
dependencies: ["2026-12-22_cip0066-phase1-lq-benchmark-gate"]
tags:
- backlog
- gpy
- "1.20"
- sparse
- lq
- defaults
---

# Task: CIP-0066 Phase 3: flip the sparse default to lq; MCMC priors parity; 1.20 validation rows

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

Change the sparse default from `stable` to `lq` in the C++ `CGp` default, the native CLI and the `gpc` façade together, keeping `stable` as the documented escape hatch. Add the MCMC priors parity test and the GPy 1.20 rows to the release validation suite.

## Acceptance Criteria

- [ ] `CGp` default `sparseLinalgMode` is `SparseLinalgLQ`; the CIP-0056 comment in `CGp.h` is updated
- [ ] `gp` CLI default and `--help` text say `lq`; `--sparse-linalg stable` still works
- [ ] `gpc` `sparse_linalg` defaults (e.g. `SparseGPRegression`, sparse classification) are `"lq"`
- [ ] Saved `.model` files that store a mode load with that mode; files without one load as before (document which)
- [ ] Tests and fixtures that assumed `stable` are updated or pin `stable` explicitly; reference and Python suites pass
- [ ] `docs/numerics.md` and the release notes describe the change and the escape hatch
- [ ] Parity test: GPy 1.20 and `gpc` both refuse HMC on the same model without priors
- [ ] CIP-0060 release validation gains GPy 1.20 runs alongside 1.16.0
- [ ] Capability-matrix sparse default row moves to `ok`

## Implementation Notes

Merge only after Phase 1 shows `numerical_stability/` has no new `lq` failures. The REQ-0007 timing outcome from Phase 1 does not block this merge, but it does block the 0.2.0 release.

## Related

- CIP: 0066, 0056, 0060

## Progress Updates

### 2026-12-22

Task created with Proposed status; waits on Phase 1.

### 2026-12-23

On hold. The GPy 1.20 performance gate shows `lq` slower on some paths, and the cause is not yet understood. Neil's decision: investigate further before flipping the default. The outcome may be that `lq` stays an option and `stable` remains the default, in which case this task is rewritten rather than closed as written. Do not flip the default until the investigation concludes.

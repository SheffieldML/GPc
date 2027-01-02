---
id: "2026-12-29_cip0068-phase0-accuracy-job"
title: "CIP-0068 Phase 0: accuracy of the collapsed bound and gradients by stage"
status: "Completed"
priority: "High"
created: "2026-12-29"
last_updated: "2027-01-01"
category: "infrastructure"
related_cips: ["0068"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- precision
- ci
- numerics
---

# Task: CIP-0068 Phase 0: accuracy of the collapsed bound and gradients by stage

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

A job that measures the error in the DTCVAR bound and its gradients with chosen stages in FP32, and checks that the FP64 paths keep full double accuracy. Unlike the speed job it can fail a pull request.

## Acceptance Criteria

- [x] Grid over N, M, noise, lengthscale and kernel
- [x] FP64 bound and gradients checked against an independent calculation on data with full double mantissas
- [x] The check fails when the `DTRANSR` rounding fault is put back
- [x] Reports through the CIP-001A `METRIC` stream
- [x] Runs in CI and can fail

## Implementation Notes

The `DTRANSR` fault gave relative gradient errors of about 1e-4 and passed a test that used small integers.

## Related

- CIP: 0068

## Progress Updates

### 2026-12-29

Task created on acceptance of CIP-0068.

`benchPrecision accuracy` passes on the M2 and exits with an error when the `DTRANSR` rounding is put back (checked in a scratch build). The CIP gradient limit is not met by any FP32 stage; that is reported, not enforced. Left: the first CI run.

### 2027-01-01

Passed in the first 24 CI runs; counts are in `bench/precision/results/2027-01-01_ubuntu.md`. That it can fail was checked in the scratch build, not in CI.

---
id: "2026-12-29_cip0068-phase0-speed-job"
title: "CIP-0068 Phase 0: speed of each stage in single and double precision"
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
- benchmark
---

# Task: CIP-0068 Phase 0: speed of each stage in single and double precision

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

A C++ benchmark that times the kernel, solve, product and factorisation stages in FP64 and FP32, and estimates the whole evaluation with gradients. No library code changes.

## Acceptance Criteria

- [x] Both precisions alternate in one process on one pinned thread
- [x] Whole evaluation with gradients reported for N=10,000 and M of 200 and 500
- [x] Repeated runs on macOS recorded under `bench/`
- [x] Runs in CI on Ubuntu and only warns
- [x] Ubuntu result recorded

## Implementation Notes

Conversions to and from FP32 are part of the cost of a mixed mode, because `CMatrix` stores doubles. Report the result with and without them.

## Related

- CIP: 0068

## Progress Updates

### 2026-12-29

Task created on acceptance of CIP-0068.

`benchPrecision speed` and the CI workflow are written, and the M2 is recorded in `bench/precision/results/`. Left: the first CI run, which gives the Ubuntu result.

### 2027-01-01

24 Ubuntu runs are recorded in `bench/precision/results/2027-01-01_ubuntu.md`. None met the CPU rule.

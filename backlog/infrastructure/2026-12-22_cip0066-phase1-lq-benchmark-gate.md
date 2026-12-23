---
id: "2026-12-22_cip0066-phase1-lq-benchmark-gate"
title: "CIP-0066 Phase 1: benchmark gpc lq against GPy 1.20 lq (REQ-0007 gate)"
status: "In Progress"
priority: "High"
created: "2026-12-22"
last_updated: "2026-12-23"
category: "infrastructure"
related_cips: ["0066", "0056", "0013"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- gpy
- "1.20"
- sparse
- lq
- benchmark
- performance
---

# Task: CIP-0066 Phase 1: benchmark gpc lq against GPy 1.20 lq (REQ-0007 gate)

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

The sparse default flips to `lq` (CIP-0066, decided 2026-12-22). REQ-0007's 1.3× sparse bar applies to the shipped default and is Validated today on `stable`. Measure `gpc` `lq` and `stable` against GPy `main` (1.20.0.dev, default `lq`) on the CIP-0013 cache-busting protocol, and run the `numerical_stability/` suite for both modes. Due by GPy's scope checkpoint, **2027-01-11**.

## Acceptance Criteria

- [x] VarDTC and FITC timings for `gpc` `lq`, `gpc` `stable`, GPy 1.20 `lq` (and GPy 1.16.1 `stable` for continuity) on the q=2, one-thread, N=10k, M=200 protocol, recorded under `bench/cip0066_lq/`
- [x] Ratio `gpc lq / GPy 1.20 lq` stated for each; pass/fail against 1.3× recorded in CIP-0066
- [x] `numerical_stability/` (including `compare_sparse_modes.py`) run for `lq` and `stable`; no new failures for `lq`
- [x] If the bar fails: a follow-up task or CIP for LQ performance is opened, and 0.2.0 is marked blocked in CIP-0066
- [ ] Timings re-run on AC power with Low Power Mode off, and the CIP-0066 outcome confirmed or corrected

## Implementation Notes

Use the CIP-0013 cache-busting harness (`bench/run_bench.py`, `bench/run_timing_cases.py`); the 2026-11-22 CoE showed that timings without parameter perturbation reuse cached factorisations. CIP-0056's 2.1× LQ figure was against GPy `stable`, so it does not predict this ratio.

`bench/run_bench.py --gpy-sparse-linalg {lq,stable,legacy}` selects GPy's path (GPy ≥ 1.20 only); `GPC_SPARSE_LINALG=lq` and `compare_sparse_modes.py --modes stable,lq` drive the stability suite in LQ mode.

## Related

- CIP: 0066, 0056, 0013
- Documentation: `bench/cip0066_lq/README.md`, `bench/cip0056_close/README.md`, `numerical_stability/README.md`, `coe/2026-11-22_cip0013-bench-cache-reuse.md`
- Follow-up: `backlog/features/2026-12-23_cip0066-lq-performance.md`

## Progress Updates

### 2026-12-22

Task created with Ready status after CIP-0066 Accepted.

### 2026-12-23

In Progress. Provisional gate run (battery, Low Power Mode on): `gpc lq / GPy 1.20 lq` is 1.95× for VarDTC (fail) and 1.26× for FITC (at the bar; repeats up to 1.64×). `gpc stable` is 0.66× / 0.82×. The stability suite passes identically under `stable` and `lq`. LQ performance follow-up opened; 0.2.0 marked blocked in CIP-0066. Remaining: re-run on AC power.

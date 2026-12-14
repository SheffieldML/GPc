---
id: "2026-12-13_ep-rank1-site-updates"
title: "EP sequential rank-1 site updates (dense first; sparse unless DTC already fine)"
status: "Completed"
priority: "High"
created: "2026-12-13"
last_updated: "2026-12-14"
category: "features"
related_cips: ["0033", "005D"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ep
- performance
- classification
- gpy
- sparse
---

# Task: EP rank-1 site updates (dense + sparse)

> **Note**: Substantial algorithmic change — draft a CIP (HOW) before coding; this backlog tracks the outcome and evidence from the GPyc 0.1.0 vs GPy fit-time report.

## Description

GPyc 0.1.0 vs GPy 1.16.0 end-to-end fit benchmarks match predictions everywhere, but dense EP classification (moons, N=300) took ~39 s in GPyc vs ~1.8 s in GPy (five GPy `optimize()` rounds to reach the same result). Accuracy and log-loss agreed.

Root cause is the EP *schedule*, not language overhead. GPy’s default EP uses sequential site updates with rank-1 `DSYR` posterior updates (`parallel_updates=False`). GPc’s `CEpInference::run` updates all sites in parallel, then calls `recomputePosterior` (full Cholesky + full Σ, plus element-wise `getVal`/`setVal` loops) every outer sweep. That makes each hyperparameter objective/gradient evaluation far more expensive during SCG. The same idea applies to DTC / sparse EP (`runDTC`): GPy has a DTC `_update_rank1` on the inducing posterior.

**Delivery order:** dense FTC first (where the measured gap is). Then sparse EP in the **same CIP**, unless a short profile shows `SparseGPClassification` / EPDTC fit time is already competitive with GPy under the same protocol—in which case document that and leave DTC on its current schedule.

Keep the current parallel full-recompute path available (or as a fallback) with matching marginals on fixtures.

## Acceptance Criteria

- [x] Dense FTC EP default schedule matches GPy: sequential sites + rank-1 covariance update (or documented equivalent asymptotic cost)
- [x] `testEp` / classification fixtures still agree with GPy (or in-repo) log marginal, latent mean/var, and `dL/dK` to project tolerances
- [x] Parallel / full-recompute path retained or explicitly gated; behaviour documented on `CEpInference` / `GPClassification`
- [x] Fit-time recheck on the moons-style N≈300 EP task: GPyc within ~2× of GPy under `OPENBLAS_NUM_THREADS=1` (same start, comparable optimiser budget), or a CIP revises the bar with evidence
- [x] Sparse EP (`runDTC` / EPDTC): either sequential rank-1 in the same CIP with fixture parity, **or** a written profile showing fit time already within ~2× of GPy (same protocol) so DTC can stay as-is
- [x] CIP drafted and Accepted before implementation starts (natural breakpoint)

## Implementation Notes

- Primary code: `CEpInference.cpp` / `.h` (`run`, `recomputePosterior`); mirror GPy `posteriorParams._update_rank1` (`DSYR` / `CMatrix` syr).
- Sparse path: `runDTC` and GPy `posteriorParamsDTC._update_rank1`; façade `SparseGPClassification` / CIP-005D surfaces.
- Keep power-EP `eta` / damping `delta` semantics; knobs already on `CGp` / façade (CIP-005C Wave 2).
- Element-wise loops inside any remaining full recompute overlap [CIP-005B](../../cip/cip005B.md) (bulk `CMatrix`); do not block rank-1 on finishing 005B, but prefer BLAS primitives for the rank-1 path.
- Evidence source: external GPyc↔GPy fit harness (`bench.py`: `clf` task); optional follow-up to land a slim case under `bench/` later (add a sparse-EP case if profiling DTC).

## Related

- CIP: 0033 (dense EP); 005D (sparse EP / EPDTC); follow-on CIP TBD for this work
- Related: CIP-005B (bulk / no element access on hot paths)
- REQ: competitive classification experience under [REQ-0007](../../requirements/req0007_competitive-default-build.md) spirit (fit-time, not only one-eval); parity under [REQ-0019](../../requirements/req0019_nonconjugate-inference-ep-laplace.md)
- Docs: [docs/python-facade.md](../../docs/python-facade.md) EP classification surface
- PR: [#246](https://github.com/SheffieldML/GPc/pull/246)

## Progress Updates

### 2026-12-13

Task created from GPyc 0.1.0 vs GPy fit-time report (EP classification 20–25× slower; same accuracy). Proposed until a CIP is Accepted.

### 2026-12-13 (scope)

Widened: dense first for the measured gap; sparse EP in the same CIP unless profiling shows DTC already competitive. Not permanently out of scope.

### 2026-12-13 (delivery)

In progress on `ep-rank1-site-updates` (branched from `origin/main`). Dense FTC uses GPy's sequential rank-1 site update, with the Cholesky refresh still once per sweep and `Wi` only on the last posterior. `CGp::optimise` holds sites fixed after one full EP (GPy alternated mode) and refreshes the Gaussian term per step. DTC gets the same alternated refresh and site warm-start; a per-site refactor of the inducing Cholesky is not the default, because that is one `O(M^3 + M^2 N)` factorisation per datum per sweep.

### 2026-12-14

Merged as [#246](https://github.com/SheffieldML/GPc/pull/246). Status → Completed. Backlog checkboxes closed to match `main` (`CEpInference::rank1Update`, sequential default, alternated `optimise`, DTC warm-start without per-site inducing refactor).
